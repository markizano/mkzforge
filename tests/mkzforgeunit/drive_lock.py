'''
Tests for KIZANO-247: DEBUG env parsing and the Google Drive mutex.

Tests verify:
- DEBUG only turns on for explicit truthy values, so DEBUG=0 no longer enables debug mode
- list_folder waits for, then gives up on, a download holding the Drive lock
- download_file waits for an in-flight Drive operation instead of failing
- The Drive lock is released when the wrapped operation raises
'''

import os
import time
import importlib
import threading
import unittest
from unittest.mock import patch

from kizano import getLogger
log = getLogger(__name__)


class TestDebugFlag(unittest.TestCase):

    def _reload_const(self, value):
        env = {k: v for k, v in os.environ.items() if k != 'DEBUG'}
        if value is not None:
            env['DEBUG'] = value
        with patch.dict(os.environ, env, clear=True):
            from mkzforge import const
            return importlib.reload(const)

    def tearDown(self):
        # Restore const.DEBUG for the rest of the suite.
        from mkzforge import const
        importlib.reload(const)

    def test_debug_truthy_values(self):
        for value in ('1', 'true', 'True', 'yes', 'on', ' 1 '):
            self.assertIs(self._reload_const(value).DEBUG, True, f'DEBUG={value!r}')

    def test_debug_falsy_values(self):
        for value in (None, '', '0', 'false', 'False', 'no', 'off'):
            self.assertIs(self._reload_const(value).DEBUG, False, f'DEBUG={value!r}')


class TestDriveLock(unittest.TestCase):

    def setUp(self):
        from mkzforge import grive
        self.grive = grive
        # Fail loudly instead of hanging the suite if a test leaves the lock held.
        self.assertTrue(self.grive._DRIVE_LOCK.acquire(timeout=5), 'Drive lock leaked from a prior test')
        self.grive._DRIVE_LOCK.release()

    def _hold_lock_in_download(self, hold_seconds: float) -> threading.Thread:
        '''Start a fake download that holds the Drive lock for `hold_seconds`.'''
        started = threading.Event()

        def fake_download(file_id, destination):
            started.set()
            time.sleep(hold_seconds)
            return destination

        patcher = patch.object(self.grive, '_download_file', side_effect=fake_download)
        patcher.start()
        self.addCleanup(patcher.stop)
        worker = threading.Thread(target=self.grive.download_file, args=('fid', '/tmp/x.mp4'))
        worker.start()
        self.assertTrue(started.wait(timeout=5), 'Fake download never started')
        return worker

    def test_list_waits_for_short_download(self):
        worker = self._hold_lock_in_download(0.5)
        with patch.object(self.grive, '_list_folder', return_value=[{'id': 'a'}]) as lister:
            files = self.grive.list_folder({})
        worker.join()
        self.assertEqual(files, [{'id': 'a'}])
        lister.assert_called_once()

    def test_list_raises_busy_when_download_outlasts_timeout(self):
        worker = self._hold_lock_in_download(1.5)
        with patch.object(self.grive, 'LIST_LOCK_TIMEOUT', 0.2), \
             patch.object(self.grive, '_list_folder') as lister:
            # LIST_LOCK_TIMEOUT is read at call time, so the patched value applies.
            with self.assertRaises(self.grive.DriveBusyError):
                self.grive.list_folder({})
        worker.join()
        lister.assert_not_called()

    def test_downloads_are_serialized(self):
        active = []
        overlap = []
        lock = threading.Lock()

        def fake_download(file_id, destination):
            with lock:
                active.append(file_id)
                if len(active) > 1:
                    overlap.append(tuple(active))
            time.sleep(0.2)
            with lock:
                active.remove(file_id)
            return destination

        with patch.object(self.grive, '_download_file', side_effect=fake_download):
            workers = [
                threading.Thread(target=self.grive.download_file, args=(f'f{i}', f'/tmp/{i}.mp4'))
                for i in range(3)
            ]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
        self.assertEqual(overlap, [], 'Downloads ran concurrently')

    def test_lock_released_on_error(self):
        with patch.object(self.grive, '_download_file', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.grive.download_file('fid', '/tmp/x.mp4')
        self.assertTrue(self.grive._DRIVE_LOCK.acquire(blocking=False), 'Lock not released after error')
        self.grive._DRIVE_LOCK.release()
