'''
Google Drive integration for mkzforge.
Handles OAuth2 authentication and file operations using the Drive v3 API.
'''

import os
import json
import hashlib
import threading
from contextlib import contextmanager
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import Flow
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from mkzforge import getLogger

log = getLogger(__name__)

TOKEN_PATH = os.path.expanduser('~/.config/mkzforge/grive_token.json')
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']

# The web server runs every request in a CherryPy worker thread, and in DEBUG mode the whole
# pipeline runs in that thread too. Listing the Drive folder while a download was streaming
# returned a 500 ("Unable to find the server at www.googleapis.com"), so Drive API calls in this
# process are serialized through this lock. A threading lock is enough because downloads always
# run in the request thread, never in the multiprocessing worker.
_DRIVE_LOCK = threading.Lock()

# A download of a 400 MB upload holds the lock for over a minute. Listing gives up after this many
# seconds instead of waiting it out, so UI polls don't pile up in the CherryPy thread pool.
LIST_LOCK_TIMEOUT = 10


class DriveBusyError(RuntimeError):
    '''Raised when the Drive lock stays held by another operation past the caller's timeout.'''


@contextmanager
def _drive_lock(operation: str, timeout: float = -1):
    '''
    Hold the process-wide Drive lock for the duration of `operation`.
    A negative `timeout` waits indefinitely, matching `threading.Lock.acquire()`.
    Raises DriveBusyError if the lock isn't acquired within `timeout` seconds.
    '''
    if not _DRIVE_LOCK.acquire(blocking=False):
        log.info(f'Google Drive is busy; {operation} is waiting for the Drive lock.')
        if not _DRIVE_LOCK.acquire(timeout=timeout):
            log.error(f'Google Drive lock not acquired within {timeout}s for {operation}.')
            raise DriveBusyError(
                f'Google Drive is busy with another operation. Retry {operation} shortly.'
            )
    try:
        yield
    finally:
        _DRIVE_LOCK.release()


def _load_token() -> dict:
    if os.path.exists(TOKEN_PATH):
        with open(TOKEN_PATH, 'r') as f:
            return json.load(f)
    return {}


def _save_token(data: dict) -> None:
    os.makedirs(os.path.dirname(TOKEN_PATH), exist_ok=True)
    with open(TOKEN_PATH, 'w') as f:
        json.dump(data, f)
    os.chmod(TOKEN_PATH, 0o600)


def _get_credentials():
    token_data = _load_token()
    if not token_data.get('token'):
        return None
    return Credentials(
        token=token_data.get('token'),
        refresh_token=token_data.get('refresh_token'),
        token_uri=token_data.get('token_uri', 'https://oauth2.googleapis.com/token'),
        client_id=token_data.get('client_id'),
        client_secret=token_data.get('client_secret'),
        scopes=token_data.get('scopes', SCOPES),
    )


def is_authenticated() -> bool:
    '''Returns True if a valid, non-expired token exists at TOKEN_PATH.'''
    log.info('Checking Google Drive authentication status.')
    if not os.path.exists(TOKEN_PATH):
        log.info('No token file found — not authenticated.')
        return False
    creds = _get_credentials()
    if creds is None:
        log.info('Token data missing — not authenticated.')
        return False
    if creds.valid:
        log.info('Token is valid.')
        return True
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_data = _load_token()
            token_data['token'] = creds.token
            _save_token(token_data)
            log.info('Token refreshed successfully.')
            return True
        except Exception as e:
            log.warning(f'Token refresh failed: {e}')
            return False
    log.info('Token is invalid and cannot be refreshed.')
    return False


def get_auth_url(cfg: dict, redirect_uri: str) -> str:
    '''Starts the OAuth2 flow and returns the authorization URL.

    google-auth-oauthlib 1.3+ defaults autogenerate_code_verifier=True, so a
    PKCE code_challenge is included in the authorization URL.  The matching
    code_verifier is persisted in the token file under _pending_code_verifier
    so that handle_oauth_callback can supply the same one when exchanging the
    code — failing to do so causes Google to return invalid_grant.
    '''
    log.info(f'Building OAuth2 authorization URL with redirect_uri={redirect_uri}')
    client_config = {
        'web': {
            'client_id': cfg.get('google', {}).get('client_id', ''),
            'client_secret': cfg.get('google', {}).get('client_secret', ''),
            'auth_uri': 'https://accounts.google.com/o/oauth2/auth',
            'token_uri': 'https://oauth2.googleapis.com/token',
            'redirect_uris': [redirect_uri],
        }
    }
    flow = Flow.from_client_config(client_config, scopes=SCOPES)
    flow.redirect_uri = redirect_uri
    auth_url, _state = flow.authorization_url(access_type='offline', prompt='consent')

    # Persist the PKCE code_verifier so the callback can present the same one.
    token_data = _load_token()
    token_data['_pending_code_verifier'] = flow.code_verifier
    _save_token(token_data)

    log.info('OAuth2 authorization URL generated.')
    return auth_url


def handle_oauth_callback(cfg: dict, authorization_response: str, redirect_uri: str) -> None:
    '''Exchanges the full OAuth2 authorization response URL for credentials and stores the token.

    `authorization_response` must be the complete redirect URL including all query
    parameters (state, code, scope, iss, etc.) that Google appended.

    The PKCE code_verifier stored by get_auth_url is read back and passed to
    Flow.from_client_config so fetch_token sends the matching verifier — without
    it Google returns (invalid_grant) Missing code verifier.
    '''
    log.info(f'Exchanging OAuth2 authorization response for credentials, redirect_uri={redirect_uri}')
    # HTTPS is required for the OAuth2 exchange. Insecure HTTP transport is intentionally
    # NOT enabled: deployments must terminate TLS (e.g. https://mkzforge.asthralios.net/).
    if redirect_uri.startswith('http://'):
        raise RuntimeError(
            'Refusing to perform OAuth2 exchange over insecure HTTP. '
            f'redirect_uri must use HTTPS, got: {redirect_uri}'
        )
    client_config = {
        'web': {
            'client_id': cfg.get('google', {}).get('client_id', ''),
            'client_secret': cfg.get('google', {}).get('client_secret', ''),
            'auth_uri': 'https://accounts.google.com/o/oauth2/auth',
            'token_uri': 'https://oauth2.googleapis.com/token',
            'redirect_uris': [redirect_uri],
        }
    }
    # Restore the PKCE code_verifier saved during get_auth_url.
    token_data = _load_token()
    code_verifier = token_data.pop('_pending_code_verifier', None)
    log.info(f'PKCE code_verifier present: {code_verifier is not None}')

    flow = Flow.from_client_config(
        client_config, scopes=SCOPES, code_verifier=code_verifier
    )
    flow.redirect_uri = redirect_uri
    flow.fetch_token(authorization_response=authorization_response)
    creds = flow.credentials
    token_data.update({
        'token': creds.token,
        'refresh_token': creds.refresh_token,
        'token_uri': creds.token_uri,
        'client_id': creds.client_id,
        'client_secret': creds.client_secret,
        'scopes': list(creds.scopes) if creds.scopes else SCOPES,
    })
    _save_token(token_data)
    log.info('OAuth2 credentials saved to token file.')


def _list_folder(cfg: dict) -> list:
    '''Lists video files in the configured Google Drive folder.

    Uses cfg['google']['folder'] as the logical path, caches the resolved
    folder_id in the token file to avoid repeated API lookups.
    Returns [{id, name, size, mimeType, modifiedTime}] for video/* files only.
    '''

    folder_path = cfg.get('google', {}).get('folder', 'mkzforge/input')
    log.info(f'Listing Google Drive folder: {folder_path}')

    creds = _get_credentials()
    if creds is None:
        raise RuntimeError('Not authenticated with Google Drive.')

    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_data = _load_token()
        token_data['token'] = creds.token
        _save_token(token_data)

    service = build('drive', 'v3', credentials=creds)

    token_data = _load_token()
    folder_id = token_data.get('folder_id')
    cached_path = token_data.get('folder_path')

    if not folder_id or cached_path != folder_path:
        log.info(f'Resolving folder path to Drive ID: {folder_path}')
        folder_id = _resolve_folder_path(service, folder_path)
        token_data['folder_id'] = folder_id
        token_data['folder_path'] = folder_path
        _save_token(token_data)
        log.info(f'Resolved folder ID: {folder_id}')

    # `build()` returns a dynamically-generated Resource; its methods are created at
    # runtime from the API discovery doc, so static analyzers can't see `.files()`.
    results = service.files().list(  # pylint: disable=no-member
        q=f"'{folder_id}' in parents and mimeType contains 'video/' and trashed=false",
        fields='files(id, name, size, mimeType, modifiedTime)',
        pageSize=100,
    ).execute()

    files = results.get('files', [])
    log.info(f'Found {len(files)} video file(s) in Drive folder.')
    return files


def list_folder(cfg: dict) -> list:
    '''
    Lists video files in the configured Google Drive folder while holding the Drive lock.
    Raises DriveBusyError if a download holds the lock longer than LIST_LOCK_TIMEOUT.
    '''
    with _drive_lock('listing the Drive folder', timeout=LIST_LOCK_TIMEOUT):
        return _list_folder(cfg)


def _resolve_folder_path(service, folder_path: str) -> str:
    '''Resolves a slash-separated path string to a Google Drive folder ID.'''
    parts = [p for p in folder_path.strip('/').split('/') if p]
    parent_id = 'root'
    for part in parts:
        query = (
            f"name='{part}' and '{parent_id}' in parents"
            " and mimeType='application/vnd.google-apps.folder' and trashed=false"
        )
        results = service.files().list(q=query, fields='files(id, name)').execute()
        folders = results.get('files', [])
        if not folders:
            raise RuntimeError(f"Folder segment not found: '{part}' in path '{folder_path}'")
        parent_id = folders[0]['id']
    return parent_id


# Drive file checksums, strongest first. Drive offers no SHA-512; SHA-1 and MD5 are fallbacks for
# the rare file where Drive returns no SHA-256 ("if available" in the Drive API docs).
CHECKSUM_FIELDS = (
    ('sha256Checksum', 'sha256'),
    ('sha1Checksum', 'sha1'),
    ('md5Checksum', 'md5'),
)
DRIVE_METADATA_FIELDS = 'name,size,' + ','.join(field for field, _ in CHECKSUM_FIELDS)
# Read size for hashing local files; large enough to keep a 400 MB video to a few hundred reads.
HASH_CHUNK_SIZE = 1024 * 1024


def _expected_checksum(metadata: dict) -> tuple[str, str] | None:
    '''Return (hashlib algorithm, hex digest) for the strongest checksum Drive provided.'''
    for field, algorithm in CHECKSUM_FIELDS:
        if metadata.get(field):
            return algorithm, metadata[field].lower()
    return None


def _file_digest(path: str, algorithm: str) -> str:
    '''Hex digest of a local file, read in chunks so large videos don't load into memory.'''
    digest = hashlib.new(algorithm)
    with open(path, 'rb') as fd:
        for chunk in iter(lambda: fd.read(HASH_CHUNK_SIZE), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _matches_drive_file(path: str, metadata: dict) -> bool:
    '''
    True when the local file at `path` has the same size and checksum as the Drive file.
    The size check runs first, so a partial or different file is rejected without hashing it.
    Returns False when Drive provides no checksum, because the file can't be confirmed.
    '''
    if not os.path.isfile(path):
        return False
    expected_size = metadata.get('size')
    local_size = os.path.getsize(path)
    if expected_size is not None and local_size != int(expected_size):
        log.info(f'{path} is {local_size} bytes; Drive reports {expected_size} bytes.')
        return False
    expected = _expected_checksum(metadata)
    if expected is None:
        log.warning(f'Google Drive returned no checksum for {metadata.get("name", path)}; '
                    'the file cannot be verified.')
        return False
    algorithm, expected_digest = expected
    actual_digest = _file_digest(path, algorithm)
    if actual_digest != expected_digest:
        log.info(f'{path} {algorithm} {actual_digest} does not match Drive ({expected_digest}).')
        return False
    log.info(f'{path} matches Drive {algorithm} checksum {expected_digest}.')
    return True


def _download_file(file_id: str, destination: str) -> str:
    '''Streams a file from Google Drive to destination using MediaIoBaseDownload.

    Skips the download when `destination` already holds the same file, by size and checksum.
    Otherwise it downloads to `destination + '.part'`, verifies the result against Drive's size and
    checksum, then renames it into place, so an interrupted or corrupted download never sits at
    `destination` looking complete.

    Returns the destination path. Raises RuntimeError when the downloaded file doesn't match.
    '''
    creds = _get_credentials()
    if creds is None:
        raise RuntimeError('Not authenticated with Google Drive.')

    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_data = _load_token()
        token_data['token'] = creds.token
        _save_token(token_data)

    service = build('drive', 'v3', credentials=creds)
    files = service.files()  # pylint: disable=no-member
    metadata = files.get(fileId=file_id, fields=DRIVE_METADATA_FIELDS).execute()

    if _matches_drive_file(destination, metadata):
        log.info(f'Skipping GDrive download file_id={file_id}: {destination} is already complete.')
        return destination

    log.info(f'Downloading GDrive file_id={file_id} to {destination}')
    dest_dir = os.path.dirname(destination)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)

    partial = f'{destination}.part'
    try:
        with open(partial, 'wb') as fd:
            downloader = MediaIoBaseDownload(fd, files.get_media(fileId=file_id))
            done = False
            while not done:
                status, done = downloader.next_chunk()
                if status:
                    log.info(f'GDrive download {file_id}: {int(status.progress() * 100)}%')

        # Only an unverifiable file (no checksum from Drive) is accepted without a checksum match;
        # _matches_drive_file has already logged a warning for it.
        if not _matches_drive_file(partial, metadata) and _expected_checksum(metadata) is not None:
            raise RuntimeError(f'Downloaded GDrive file_id={file_id} does not match its Drive '
                               'size or checksum.')
        os.replace(partial, destination)
    except Exception as e:
        log.error(f'GDrive download failed for file_id={file_id} to {destination}: {e}')
        if os.path.exists(partial):
            os.unlink(partial)
        raise

    size = os.path.getsize(destination)
    log.info(f'Saved from GDrive: {destination} ({size} bytes)')
    return destination


def download_file(file_id: str, destination: str) -> str:
    '''
    Downloads a Drive file while holding the Drive lock.
    Waits for any in-flight Drive operation to finish rather than failing the upload.
    '''
    with _drive_lock(f'downloading file_id={file_id}'):
        return _download_file(file_id, destination)
