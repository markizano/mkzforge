'''
Tests for KIZANO-249: rotation and orientation detection, and orientation-shaped thumbnails.

Tests verify:
- parseRotation() handles the empty, multi-line and negative output ffprobe prints
- getVideoRotation()/getVideoOrientation() on real clips (needs ffmpeg/ffprobe on PATH)
- The SVG template canvas is 1024x576 for landscape and 1024x1820 for portrait
- generate_thumbnail() asks Gemini for 16:9 or 9:16 instead of the 1:1 default
'''

import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from kizano import getLogger
log = getLogger(__name__)

HAVE_FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))


class TestParseRotation(unittest.TestCase):

    def test_parse_rotation(self):
        from mkzforge.videos import parseRotation
        cases = {
            '': 0,
            '\n': 0,
            '\n\n': 0,      # MKV with video and audio streams and no rotation
            ',90\n': 90,
            '90,\n': 90,
            ',-90\n': 270,  # Display matrix counter-clockwise angle
            '-180.00\n': 180,
            '270\n': 270,
        }
        for output, expected in cases.items():
            self.assertEqual(parseRotation(output), expected, f'output={output!r}')


@unittest.skipUnless(HAVE_FFMPEG, 'ffmpeg and ffprobe are required')
class TestOrientationOnClips(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='mkzforge-orientation-')
        cls.landscape_mkv = cls._encode('landscape.mkv', '64x36')
        cls.portrait_mkv = cls._encode('portrait.mkv', '36x64')
        landscape_mp4 = cls._encode('landscape.mp4', '64x36')
        # Phones record landscape-shaped frames with a 90 degree display matrix.
        cls.rotated_mp4 = os.path.join(cls.tmp, 'rotated.mp4')
        subprocess.run(
            ['ffmpeg', '-v', 'error', '-y', '-display_rotation', '90', '-i', landscape_mp4,
             '-c', 'copy', cls.rotated_mp4],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _encode(cls, name: str, size: str) -> str:
        path = os.path.join(cls.tmp, name)
        subprocess.run(
            ['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc=size={size}:rate=5',
             '-f', 'lavfi', '-i', 'anullsrc', '-t', '1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
             '-c:a', 'aac', path],
            check=True,
        )
        return path

    def test_unrotated_mkv_has_no_warning(self):
        from mkzforge import videos
        with patch.object(videos.log, 'warning') as warning:
            self.assertEqual(videos.getVideoRotation(self.landscape_mkv), 0)
        warning.assert_not_called()

    def test_rotated_mp4(self):
        from mkzforge import videos
        self.assertIn(videos.getVideoRotation(self.rotated_mp4), (90, 270))
        self.assertEqual(videos.getVideoOrientation(self.rotated_mp4), 'portrait')

    def test_orientation(self):
        from mkzforge import videos
        self.assertEqual(videos.getVideoOrientation(self.landscape_mkv), 'landscape')
        self.assertEqual(videos.getVideoOrientation(self.portrait_mkv), 'portrait')


class TestThumbnailShape(unittest.TestCase):

    def test_canvas_height(self):
        from mkzforge import genimg
        self.assertEqual(round(1024 * genimg.canvas_height_ratio('landscape')), 576)
        self.assertEqual(round(1024 * genimg.canvas_height_ratio('portrait')), 1820)
        self.assertEqual(genimg.compute_thumbnail_typography('Scam Job', 'portrait')['canvasHeight'],
                         1024 * 16 / 9)

    def test_template_svg_dimensions(self):
        from mkzforge import genimg
        cwd = os.getcwd()
        tmp = tempfile.mkdtemp(prefix='mkzforge-svg-')
        try:
            os.chdir(tmp)
            os.mkdir('build')
            with patch.object(genimg, 'Popen') as popen:
                popen.return_value.returncode = 0
                for orientation, height in (('landscape', 576), ('portrait', 1820)):
                    genimg.generate_template('LinkedIn Scam Job', orientation)
                    svg = open('build/thumbnail.svg').read()
                    self.assertIn(f'width="1024" height="{height}"', svg, orientation)
        finally:
            os.chdir(cwd)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_gemini_aspect_ratio(self):
        from mkzforge import genimg
        for orientation, aspect in (('landscape', '16:9'), ('portrait', '9:16')):
            client = MagicMock()
            client.models.generate_content.return_value.candidates[0].content.parts = []
            with patch.object(genimg, 'generate_template', return_value='build/thumbnail.png'), \
                 patch.object(genimg.Image, 'open'), \
                 patch.object(genimg, 'getClient', return_value=client):
                genimg.generate_thumbnail('Scam Job', 'transcript', orientation)
            config = client.models.generate_content.call_args.kwargs['config']
            self.assertEqual(config.image_config.aspect_ratio, aspect, orientation)
