'''
Tests for KIZANO-251: redact secrets from configs before they're logged.

Tests verify:
- Secret-named keys are redacted at any depth, in dicts, lists and tuples
- snake_case, kebab-case and camelCase secret keys all match
- Non-secret keys that contain a secret word as a substring (e.g. `max_tokens`) stay readable
- Empty secrets stay visible as unset, and the input is never modified
- `mkzforge <action>` logs the merged config with secrets redacted
'''

import os
import sys
import copy
import unittest
from unittest.mock import patch

from kizano import getLogger
log = getLogger(__name__)

API_KEY = 'AIza-test-api-key'
CLIENT_SECRET = 'GOCSPX-test-client-secret'

# Same shape as the CLI config that leaked on 2026-11-29.
CLI_CONFIG = {
    'debug': False,
    'http_host': 'https://mkzforge.example.net',
    'google': {
        'api_key': API_KEY,
        'client_id': 'test-client-id.apps.googleusercontent.com',
        'client_secret': CLIENT_SECRET,
        'folder': 'mkzforge/input',
    },
    'silence_duration': 1.2,
}


class TestRedact(unittest.TestCase):

    def test_redacts_cli_config(self):
        from mkzforge import utils
        redacted = utils.redact(CLI_CONFIG)
        self.assertEqual(redacted['google']['api_key'], utils.REDACTED)
        self.assertEqual(redacted['google']['client_secret'], utils.REDACTED)
        # OAuth client IDs and other settings stay readable for debugging.
        self.assertEqual(redacted['google']['client_id'], CLI_CONFIG['google']['client_id'])
        self.assertEqual(redacted['google']['folder'], 'mkzforge/input')
        self.assertEqual(redacted['silence_duration'], 1.2)
        self.assertNotIn(API_KEY, str(redacted))
        self.assertNotIn(CLIENT_SECRET, str(redacted))

    def test_key_variants(self):
        from mkzforge import utils
        secret_keys = [
            'api_key', 'apiKey', 'API-KEY', 'apikey', 'client_secret', 'clientSecret',
            'refresh_token', 'access_token', 'token', 'password', 'db_passwd', 'private_key',
            'aws_secret_access_key', 'aws_access_key_id', 'Authorization', 'credentials',
        ]
        for key in secret_keys:
            self.assertEqual(utils.redact({key: 'x'})[key], utils.REDACTED, key)
        plain_keys = ['max_tokens', 'tokenizer', 'keyword', 'client_id', 'key', 'monkey', 'name']
        for key in plain_keys:
            self.assertEqual(utils.redact({key: 'x'})[key], 'x', key)

    def test_nested_lists_and_tuples(self):
        from mkzforge import utils
        data = {
            'mkzforge': {'youtube': {'client_secret': 's1'}},
            'videos': [{'metadata': {'title': 'T'}, 'auth': ({'token': 's2'},)}],
        }
        redacted = utils.redact(data)
        self.assertEqual(redacted['mkzforge']['youtube']['client_secret'], utils.REDACTED)
        self.assertEqual(redacted['videos'][0]['auth'][0]['token'], utils.REDACTED)
        self.assertIsInstance(redacted['videos'][0]['auth'], tuple)
        self.assertEqual(redacted['videos'][0]['metadata']['title'], 'T')

    def test_whole_secret_subtree(self):
        from mkzforge import utils
        redacted = utils.redact({'credentials': {'user': 'u', 'pass': 'p'}})
        self.assertEqual(redacted['credentials'], utils.REDACTED)

    def test_empty_secret_stays_visible(self):
        from mkzforge import utils
        redacted = utils.redact({'api_key': None, 'client_secret': ''})
        self.assertEqual(redacted, {'api_key': None, 'client_secret': ''})

    def test_input_not_modified(self):
        from mkzforge import utils
        original = copy.deepcopy(CLI_CONFIG)
        utils.redact(CLI_CONFIG)
        self.assertEqual(CLI_CONFIG, original)

    def test_non_mapping_values_pass_through(self):
        from mkzforge import utils
        for value in (None, 1, 'text', ['a', 1]):
            self.assertEqual(utils.redact(value), value)


class TestCliLogRedaction(unittest.TestCase):

    def test_execute_logs_redacted_config(self):
        from mkzforge import cli
        calls = []
        # Cli.getOptions() writes LOG_LEVEL into os.environ; keep that from leaking into other tests.
        with patch.object(sys, 'argv', ['mkzforge', '--log-level', 'DEBUG', 'normalize']), \
             patch.dict(os.environ, {}):
            command = cli.Cli(copy.deepcopy(CLI_CONFIG))
        with patch.dict(cli.Cli.ACTIONS, {command.config['action']: lambda cfg: calls.append(cfg) or 0}), \
             patch.object(cli, 'signal'), \
             self.assertLogs(cli.log, level='INFO') as logs:
            command.execute()
        output = '\n'.join(logs.output)
        self.assertIn('Executing action', output)
        self.assertNotIn(API_KEY, output)
        self.assertNotIn(CLIENT_SECRET, output)
        self.assertIn('***REDACTED***', output)
        # The action still receives the real config; only the log line is redacted.
        self.assertEqual(calls[0]['google']['api_key'], API_KEY)
