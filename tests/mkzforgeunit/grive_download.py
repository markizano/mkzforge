'''
Tests for KIZANO-266: skip Google Drive downloads that are already complete on disk.

Tests verify:
- A local file matching Drive's size and SHA-256 is not downloaded again
- A partial file (wrong size) or a same-size file with different content is downloaded again
- A new download is verified, renamed from `.part`, and leaves no `.part` behind
- A download that doesn't match Drive's checksum raises and leaves nothing at the destination
- SHA-1 and MD5 are used only when Drive returns no SHA-256
- A file Drive returns no checksum for is always downloaded, and accepted as is
'''

import os
import shutil
import hashlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from kizano import getLogger
log = getLogger(__name__)

CONTENT = b'job opportunity scam video bytes' * 1024
FILE_ID = '1aozW4VhC_test'


def drive_metadata(content: bytes = CONTENT, *fields: str) -> dict:
    '''Drive files.get metadata for `content`, with only the checksum `fields` given.'''
    checksums = {
        'sha256Checksum': hashlib.sha256(content).hexdigest(),
        'sha1Checksum': hashlib.sha1(content).hexdigest(),
        'md5Checksum': hashlib.md5(content).hexdigest(),
    }
    metadata = {'name': 'job-opportunity.mp4', 'size': str(len(content))}
    metadata.update({f: checksums[f] for f in fields})
    return metadata


class FakeDownloader:
    '''Stands in for MediaIoBaseDownload: writes the served bytes to the file in one chunk.'''
    served = CONTENT

    def __init__(self, fd, request):
        self.fd = fd

    def next_chunk(self):
        self.fd.write(self.served)
        return None, True


class TestGriveDownload(unittest.TestCase):

    def setUp(self):
        from mkzforge import grive
        self.grive = grive
        self.tmp = tempfile.mkdtemp(prefix='mkzforge-grive-')
        self.destination = os.path.join(self.tmp, 'resources', 'job-opportunity.mp4')
        FakeDownloader.served = CONTENT
        self.service = MagicMock()
        patches = [
            patch.object(grive, '_get_credentials', return_value=MagicMock(expired=False)),
            patch.object(grive, 'build', return_value=self.service),
            patch.object(grive, 'MediaIoBaseDownload', FakeDownloader),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _serve(self, metadata: dict) -> None:
        self.service.files.return_value.get.return_value.execute.return_value = metadata

    def _write_local(self, content: bytes) -> None:
        os.makedirs(os.path.dirname(self.destination), exist_ok=True)
        with open(self.destination, 'wb') as fd:
            fd.write(content)

    def _downloaded(self) -> bool:
        return self.service.files.return_value.get_media.called

    def _read(self) -> bytes:
        with open(self.destination, 'rb') as fd:
            return fd.read()

    def test_requests_checksum_fields(self):
        self._serve(drive_metadata(CONTENT, 'sha256Checksum'))
        self.grive.download_file(FILE_ID, self.destination)
        fields = self.service.files.return_value.get.call_args.kwargs['fields']
        for field in ('size', 'sha256Checksum', 'sha1Checksum', 'md5Checksum'):
            self.assertIn(field, fields)

    def test_skips_matching_file(self):
        self._write_local(CONTENT)
        self._serve(drive_metadata(CONTENT, 'sha256Checksum', 'sha1Checksum', 'md5Checksum'))
        self.assertEqual(self.grive.download_file(FILE_ID, self.destination), self.destination)
        self.assertFalse(self._downloaded())
        self.assertEqual(self._read(), CONTENT)

    def test_redownloads_partial_file(self):
        self._write_local(CONTENT[:100])
        self._serve(drive_metadata(CONTENT, 'sha256Checksum'))
        self.grive.download_file(FILE_ID, self.destination)
        self.assertTrue(self._downloaded())
        self.assertEqual(self._read(), CONTENT)

    def test_redownloads_same_size_different_content(self):
        self._write_local(b'x' * len(CONTENT))
        self._serve(drive_metadata(CONTENT, 'sha256Checksum'))
        self.grive.download_file(FILE_ID, self.destination)
        self.assertTrue(self._downloaded())
        self.assertEqual(self._read(), CONTENT)

    def test_new_download_leaves_no_part_file(self):
        self._serve(drive_metadata(CONTENT, 'sha256Checksum'))
        self.grive.download_file(FILE_ID, self.destination)
        self.assertEqual(self._read(), CONTENT)
        self.assertFalse(os.path.exists(f'{self.destination}.part'))

    def test_corrupt_download_raises_and_cleans_up(self):
        FakeDownloader.served = b'y' * len(CONTENT)
        self._serve(drive_metadata(CONTENT, 'sha256Checksum'))
        with self.assertRaises(RuntimeError):
            self.grive.download_file(FILE_ID, self.destination)
        self.assertFalse(os.path.exists(self.destination))
        self.assertFalse(os.path.exists(f'{self.destination}.part'))

    def test_corrupt_download_keeps_previous_file(self):
        # A failed re-download must not clobber whatever was already at the destination.
        self._write_local(CONTENT[:100])
        FakeDownloader.served = b'y' * len(CONTENT)
        self._serve(drive_metadata(CONTENT, 'sha256Checksum'))
        with self.assertRaises(RuntimeError):
            self.grive.download_file(FILE_ID, self.destination)
        self.assertEqual(self._read(), CONTENT[:100])

    def test_sha256_preferred_over_weaker_checksums(self):
        self._write_local(CONTENT)
        metadata = drive_metadata(CONTENT, 'sha256Checksum', 'sha1Checksum', 'md5Checksum')
        self._serve(metadata)
        with patch.object(self.grive, '_file_digest', wraps=self.grive._file_digest) as digest:
            self.grive.download_file(FILE_ID, self.destination)
        self.assertEqual(digest.call_args.args[1], 'sha256')

    def test_falls_back_to_sha1_then_md5(self):
        for field, algorithm in (('sha1Checksum', 'sha1'), ('md5Checksum', 'md5')):
            self._write_local(CONTENT)
            self._serve(drive_metadata(CONTENT, field))
            with patch.object(self.grive, '_file_digest', wraps=self.grive._file_digest) as digest:
                self.grive.download_file(FILE_ID, self.destination)
            self.assertEqual(digest.call_args.args[1], algorithm, field)
            self.assertFalse(self._downloaded(), field)

    def test_uppercase_checksum_matches(self):
        self._write_local(CONTENT)
        metadata = drive_metadata(CONTENT, 'sha256Checksum')
        metadata['sha256Checksum'] = metadata['sha256Checksum'].upper()
        self._serve(metadata)
        self.grive.download_file(FILE_ID, self.destination)
        self.assertFalse(self._downloaded())

    def test_no_checksum_always_downloads(self):
        self._write_local(CONTENT)
        self._serve(drive_metadata(CONTENT))
        self.grive.download_file(FILE_ID, self.destination)
        self.assertTrue(self._downloaded())
        self.assertEqual(self._read(), CONTENT)
