'''
Tests for KIZANO-248: honor `.mkzforge.defaults.metadata` instead of regenerating it.

Tests verify:
- utils.save() keeps top-level keys other than `name` and `videos`
- newVideo() seeds metadata from `.mkzforge.defaults.metadata`
- Each new video config gets its own metadata dict (no YAML aliases on save)
- generateMetadata() skips the LLM for a field the defaults provide
- generateMetadata() generates only the field the defaults leave out
- A title over 5 words is regenerated and stored as a string, not as the video config
'''

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from kizano.utils import read_yaml, write_yaml

from kizano import getLogger
log = getLogger(__name__)

TITLE = 'Job Opportunity Scam'
DESCRIPTION = 'Do not fall for this job opportunity.'


class TestMetadataDefaults(unittest.TestCase):

    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp(prefix='mkzforge-test-')
        project = os.path.join(self.tmp, 'job-op-scam')
        os.makedirs(os.path.join(project, 'build'))
        os.makedirs(os.path.join(project, 'resources'))
        os.chdir(project)
        with open('build/job-opportunity.txt', 'w') as fd:
            fd.write('Transcript of the video.')

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_project(self, metadata: dict) -> None:
        write_yaml('mkzforge.yml', {
            'name': 'job-op-scam',
            'mkzforge': {'defaults': {'metadata': metadata}},
            'videos': [],
        })

    def _fake_llm(self, *replies: str) -> MagicMock:
        client = MagicMock()
        client.invoke.side_effect = [MagicMock(content=reply) for reply in replies]
        return client

    def test_save_preserves_project_defaults(self):
        from mkzforge import utils
        self._write_project({'title': TITLE, 'description': DESCRIPTION})
        utils.save([{'input': [{'i': 'resources/job-opportunity.mkv'}]}])
        saved = read_yaml('mkzforge.yml')
        self.assertEqual(saved['mkzforge']['defaults']['metadata']['title'], TITLE)
        self.assertEqual(saved['name'], 'job-op-scam')
        self.assertEqual(len(saved['videos']), 1)

    def test_new_video_seeds_metadata(self):
        from mkzforge import videos
        self._write_project({'title': TITLE, 'description': DESCRIPTION, 'author': ''})
        video_cfg = videos.newVideo('resources/job-opportunity.mkv')
        # Empty values are dropped so they still get generated.
        self.assertEqual(video_cfg['metadata'], {'title': TITLE, 'description': DESCRIPTION})

    def test_new_video_configs_do_not_share_metadata(self):
        from mkzforge import utils, videos
        self._write_project({'title': TITLE})
        first = videos.newVideo('resources/job-opportunity.mkv')
        second = videos.newVideo('build/job-opportunity.mkv')
        self.assertIsNot(first['metadata'], second['metadata'])
        utils.save([first, second])
        with open('mkzforge.yml') as fd:
            self.assertNotIn('&id', fd.read(), 'mkzforge.yml contains YAML anchors')

    def test_new_video_without_project_file(self):
        from mkzforge import videos
        self.assertEqual(videos.newVideo('resources/job-opportunity.mkv')['metadata'], {})

    def test_generate_skips_fields_from_defaults(self):
        from mkzforge import metadata, videos
        self._write_project({'title': TITLE, 'description': DESCRIPTION})
        video_cfg = videos.newVideo('build/job-opportunity.mkv')
        client = self._fake_llm()
        with patch.object(metadata, 'getClient', return_value=client):
            metadata.generateMetadata(video_cfg, 'description')
            metadata.generateMetadata(video_cfg, 'title')
        client.invoke.assert_not_called()
        self.assertEqual(video_cfg['metadata']['title'], TITLE)
        self.assertEqual(video_cfg['metadata']['description'], DESCRIPTION)

    def test_generate_only_missing_field(self):
        from mkzforge import metadata, videos
        self._write_project({'description': DESCRIPTION})
        video_cfg = videos.newVideo('build/job-opportunity.mkv')
        client = self._fake_llm('Scam Job Warning')
        with patch.object(metadata, 'getClient', return_value=client):
            metadata.generateMetadata(video_cfg, 'description')
            metadata.generateMetadata(video_cfg, 'title')
        client.invoke.assert_called_once()
        self.assertEqual(video_cfg['metadata']['description'], DESCRIPTION)
        self.assertEqual(video_cfg['metadata']['title'], 'Scam Job Warning')

    def test_long_title_regenerates_as_string(self):
        from mkzforge import metadata, videos
        self._write_project({'description': DESCRIPTION})
        video_cfg = videos.newVideo('build/job-opportunity.mkv')
        client = self._fake_llm('This title is far too long to use', 'Short Title')
        with patch.object(metadata, 'getClient', return_value=client):
            metadata.generateMetadata(video_cfg, 'title')
        self.assertEqual(client.invoke.call_count, 2)
        self.assertEqual(video_cfg['metadata']['title'], 'Short Title')
