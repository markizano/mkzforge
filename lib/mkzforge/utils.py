'''
Ancilary utility functions to help processing.
'''
import os
import re
import time
import subprocess
import fcntl
import random
import unicodedata
from contextlib import contextmanager
from glob import glob
from kizano.utils import read_yaml, write_yaml

# Maximum lengths for free-text metadata persisted to mkzforge.yml (matches LLM prompt guidance).
MAX_TITLE_LENGTH = 200
MAX_DESCRIPTION_LENGTH = 5000

# Placeholder written in place of a secret when a config is logged.
REDACTED = '***REDACTED***'
# Key words that mark a value as a secret. Keys are matched by whole words (see `_isSecretKey`)
# rather than substrings, so keys such as `max_tokens` or `tokenizer` stay readable in logs.
_SECRET_WORDS = frozenset({
    'secret', 'secrets', 'password', 'passwd', 'passphrase', 'token', 'credential',
    'credentials', 'apikey', 'authorization', 'cookie',
})
# Two-word keys that are secrets even though neither word is on its own, e.g. `api_key`.
_SECRET_PAIRS = frozenset({
    ('api', 'key'), ('private', 'key'), ('access', 'key'), ('signing', 'key'),
    ('encryption', 'key'), ('session', 'key'),
})

from mkzforge import getLogger, notify
log = getLogger(__name__)

_gpu_vram_mb = None

PROJECT_NAME_CHECK = re.compile(r'^[A-Za-z0-9_-]*$', re.IGNORECASE)

def language(cfg: dict, video_cfg: dict) -> str:
    '''
    Try to parse out the language from the config/env.
    Definitely return a language. Default to English if nothing else.
    '''
    lang_env = os.getenv('LANGUAGE', 'en')
    lang_cfg = cfg.get('language', lang_env)
    lang_vid = video_cfg.get('language', lang_cfg)
    return lang_vid

def filename(path: str) -> str:
    '''
    Gets the filename without the extension or leading path.
    '''
    return os.path.splitext(os.path.basename(path))[0]

def name() -> str:
    '''
    Detect the name of this instance.
    '''
    return os.path.basename(os.getcwd())

def safeProjectName(name: str) -> str:
    '''
    Convert any adverse or incompatible name for a project into a safe POSIX-compatible directory
    name.
    '''
    if PROJECT_NAME_CHECK.match(name):
        return name
    # Replace path traversal characters into underscores.
    safe_name = re.sub(r'[/. #\\]', '_', name)
    # Replace non-ASCII characters into dash.
    safe_name = re.sub(r'[^\x01-\x7F]', '-', safe_name)
    return os.path.basename(safe_name.lower())

def sanitizeText(value, max_length: int, allow_newlines: bool = False) -> str:
    '''
    Filter arbitrary input text into a trusted plain-text string suitable for persisting to
    mkzforge.yml and rendering downstream (ffmpeg metadata, SVG, web). Apply this at the
    INPUT boundary (web form, LLM output) so the resulting config can be trusted; we do not
    re-escape on read.

    - Coerces to str.
    - Strips Unicode/ASCII control characters (optionally preserving newlines for prose).
    - Trims surrounding whitespace and truncates to `max_length`.
    '''
    text = str(value)
    if allow_newlines:
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        text = ''.join(ch for ch in text if ch == '\n' or unicodedata.category(ch)[0] != 'C')
    else:
        text = ''.join(ch for ch in text if unicodedata.category(ch)[0] != 'C')
    text = text.strip()
    if len(text) > max_length:
        text = text[:max_length].rstrip()
    return text

def safePath(base: str, *parts: str) -> str:
    '''
    Safely join `parts` onto `base`, guaranteeing the resolved path stays within `base`.
    Protects against path traversal (`..`) and absolute-path injection sourced from
    untrusted values (e.g. a malicious `output` in a project's mkzforge.yml).
    Raises ValueError if the resolved path escapes `base`.
    '''
    base_real = os.path.realpath(base)
    target = os.path.realpath(os.path.join(base_real, *parts))
    if target != base_real and not target.startswith(base_real + os.sep):
        raise ValueError(f'Unsafe path escapes base directory: {target!r} not within {base_real!r}')
    return target

def hasInput(videos: list[dict], artifact: str) -> bool:
    '''
    Check the list of videos.
    If the target artifact (subtitle|video) is mentioned in the inputs, return True
    '''
    for video in videos:
        for inputVid in video['input']:
            if inputVid['i'] == artifact:
                return True
    return False

def hasConcat(videos: list[dict]) -> bool:
    '''
    Does this config set have a `concat` operation?
    '''
    for video in videos:
        if 'filter_complex' not in video: continue
        for filter_complex in video['filter_complex']:
            if 'concat' in filter_complex:
                return True
    return False

def getInputIndex(videos: list[dict], artifact: str) -> int|None:
    '''
    Check the list of videos.
    Return the video index the input was found so we can extract the `video_cfg` for it.
    '''
    for i, video in enumerate(videos):
        for inputVid in video['input']:
            if inputVid['i'] == artifact:
                return i
    return None

def _isSecretKey(key) -> bool:
    '''
    True when a mapping key names a secret, such as `api_key`, `client_secret`, `refresh_token`
    or `apiKey`. camelCase is split before matching so `clientSecret` matches too.
    '''
    words = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', str(key)).lower()
    parts = [w for w in re.split(r'[^a-z0-9]+', words) if w]
    if any(w in _SECRET_WORDS for w in parts):
        return True
    return any(pair in _SECRET_PAIRS for pair in zip(parts, parts[1:]))

def redact(data):
    '''
    Return a copy of `data` that is safe to log: the value of every secret-named key, at any
    depth in dicts, lists and tuples, becomes `REDACTED`. The input isn't modified.
    Empty values (None or '') stay as they are, so the log still shows a secret is unset.
    '''
    if isinstance(data, dict):
        return {
            k: REDACTED if _isSecretKey(k) and v not in (None, '') else redact(v)
            for k, v in data.items()
        }
    if isinstance(data, (list, tuple)):
        return type(data)(redact(v) for v in data)
    return data

def load(path_prefix: str = '.') -> dict:
    '''
    Read `mkzforge.yml` config into memory.
    '''
    cfg_path = os.path.abspath(os.path.join(path_prefix, 'mkzforge.yml'))
    log.info(f'Reading {cfg_path} config...')
    return read_yaml(cfg_path)

def save(videos: list[dict]) -> None:
    '''
    Write mkzforge.yml updates to disk.
    Replaces `videos` and `name`; every other top-level key already in the file is kept.
    '''
    log.info('Writing out mkzforge.yml configuration...')
    # Writing only `name` and `videos` used to drop `.mkzforge` (including
    # `.mkzforge.defaults.metadata`) on the first save of every run, so carry other keys forward.
    existing = read_yaml('mkzforge.yml') if os.path.exists('mkzforge.yml') else None
    if not isinstance(existing, dict):
        existing = {}
    preserved = {k: v for k, v in existing.items() if k not in ('name', 'videos')}
    write_yaml('mkzforge.yml', { 'name': name(), **preserved, 'videos': videos })
    log.info('Done writing out mkzforge.yml configuration!')

def defaultMetadata() -> dict:
    '''
    Read `.mkzforge.defaults.metadata` from the project's mkzforge.yml.
    Returns a new dict on every call, so video configs never share one object; a shared object
    would make the YAML dumper emit anchors and aliases into mkzforge.yml.
    Returns {} when the file, the key, or a usable value is missing.
    '''
    if not os.path.exists('mkzforge.yml'):
        return {}
    try:
        mkzforge_cfg = read_yaml('mkzforge.yml')
    except Exception as e:
        log.error(f'Could not read mkzforge.yml for default metadata: {e}')
        return {}
    if not isinstance(mkzforge_cfg, dict):
        return {}
    defaults = ((mkzforge_cfg.get('mkzforge') or {}).get('defaults') or {}).get('metadata') or {}
    if not isinstance(defaults, dict):
        log.warning('Ignoring .mkzforge.defaults.metadata: expected a mapping.')
        return {}
    # The schema types metadata values as strings; drop empty values so they still get generated.
    return {k: str(v) for k, v in defaults.items() if v is not None and str(v).strip()}

def getMP4s() -> list[str]:
    '''
    List all MP4 files in the resources folder.
    '''
    return sorted(glob('resources/*.mp4'))

def getResources() -> list[str]:
    '''
    List all resources in the resources folder.
    '''
    return sorted(glob('resources/*.mp4') + glob('resources/*.mkv'))

def getTranscripts() -> list[str]:
    '''
    List all whisper transcripts.
    These are the TXT files in the `build/` folder.
    '''
    return sorted(glob('build/*.txt'))

def mergefilters(segments: list) -> list[str]:
    '''
    Generate and return the final `concat` filter with all the segments properly input.
    required to converge them together.

    segments: An array with as many elements that are meant to be merged.

    Returns: filter complex array that can be `.extend()`ed to define the concat.
    Outputs to [video] and [audio] streams to map.
    '''
    trim_filters = []
    if len(segments) > 1:
        video_inputs = ''.join([f'[v{i}]' for i in range(len(segments))])
        audio_inputs = ''.join([f'[a{i}]' for i in range(len(segments))])
        concat_filter = f"{video_inputs}concat=n={len(segments)}:v=1:a=0,setsar=1:1[video];{audio_inputs}concat=n={len(segments)}:v=0:a=1[audio]"
        trim_filters.append(concat_filter)
    else:
        # Single segment, just rename outputs
        trim_filters.append("[v0]null[video]")
        trim_filters.append("[a0]anull[audio]")

    return trim_filters

def get_gpu_vram_mb() -> int:
    '''
    Detect available GPU VRAM in megabytes.
    Returns 0 if no GPU detected or on error.
    '''
    global _gpu_vram_mb
    if _gpu_vram_mb is not None:
        return _gpu_vram_mb

    # Try nvidia-smi first
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            # Get first GPU's VRAM (in MB)
            vram_mb = int(result.stdout.strip().split('\n')[0])
            _gpu_vram_mb = vram_mb
            log.info(f'Detected GPU with {vram_mb} MB VRAM via nvidia-smi')
            return vram_mb
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, IndexError) as e:
        log.debug(f'nvidia-smi detection failed: {e}')

    # Try torch if available
    try:
        import torch
        if torch.cuda.is_available():
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            vram_mb = int(vram_bytes / (1024 * 1024))
            _gpu_vram_mb = vram_mb
            log.info(f'Detected GPU with {vram_mb} MB VRAM via torch')
            return vram_mb
    except (ImportError, RuntimeError) as e:
        log.debug(f'torch detection failed: {e}')

    # No GPU detected
    log.warning('No GPU detected, will use CPU or smaller models')
    _gpu_vram_mb = 0
    return 0

@contextmanager
def video_processing_lock(operation: str, lockfile_timeout: int = 3600):
    '''
    Context manager for acquiring an exclusive lock for video processing operations.

    Prevents multiple refresh or build processes from running simultaneously.
    Uses POSIX file locking (fcntl.flock) with retry logic and random delays to avoid race conditions.

    Args:
        operation: The operation name (e.g., 'refresh', 'build') for logging purposes

    Usage:
        with self.video_processing_lock('refresh'):
            # Run refresh operation
            self.process_videos()
    '''
    lockfile = os.path.expanduser('~/.mkzforge.lock')
    lock_file = None
    lock_acquired = False
    start_time = time.time()

    try:
        # Create lock file if it doesn't exist
        lock_dir = os.path.dirname(lockfile)
        if lock_dir and not os.path.exists(lock_dir):
            try:
                os.makedirs(lock_dir, mode=0o755, exist_ok=True)
            except (OSError, PermissionError) as e:
                log.error(f'Failed to create lockfile directory {lock_dir}: {e}')
                raise

        # Open/create lock file
        lock_file = open(lockfile, 'w')

        # Try to acquire lock with retry logic
        while True:
            try:
                # Try non-blocking lock first
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_acquired = True

                # Write current PID to lockfile
                lock_file.write(str(os.getpid()))
                lock_file.flush()

                log.info(f'Acquired video processing lock for {operation}: {lockfile} (PID: {os.getpid()})')
                break
            except IOError:
                # Lock is held by another process
                elapsed = time.time() - start_time
                if elapsed >= lockfile_timeout:
                    error_msg = (
                        f'Failed to acquire video processing lock for {operation} after {elapsed:.1f}s '
                        f'(timeout: {lockfile_timeout}s). '
                        f'Another mkzforge process may be stuck or still running. '
                        f'Check lockfile: {lockfile}'
                    )
                    log.error(error_msg)

                    # Send ERROR notification
                    try:
                        notify.send_notification(
                            'ERROR',
                            f'mkzforge {operation} lock timeout',
                            error_msg
                        )
                    except Exception as notify_error:
                        log.warning(f'Failed to send notification: {notify_error}')

                    raise RuntimeError(error_msg)

                # Wait 1 second + random 0.1-1.0s to mitigate race conditions
                wait_time = 1.0 + random.uniform(0.1, 1.0)
                log.warning(
                    f'Video processing lock for {operation} is held by another process. '
                    f'Waiting {wait_time:.2f}s... (elapsed: {elapsed:.1f}s/{lockfile_timeout}s)'
                )
                time.sleep(wait_time)

        # Yield control to caller (lock is held)
        yield

    finally:
        # Always release lock and close file
        if lock_file:
            if lock_acquired:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    log.info(f'Released video processing lock for {operation}: {lockfile}')
                except Exception as e:
                    log.warning(f'Error releasing video processing lock: {e}')

            try:
                lock_file.truncate(0)
                lock_file.close()
            except Exception as e:
                log.warning(f'Error closing lock file: {e}')

@contextmanager
def project_lock(project_path: str):
    '''
    Non-blocking exclusive lock scoped to a single project directory.

    Unlike `video_processing_lock` (which serializes GPU/build work process-wide and waits),
    this guards concurrent operations against the *same* project directory. If another
    operation already holds the lock for this project, we reject immediately rather than
    queueing, so a second request against an in-flight project fails fast.

    Usage:
        with project_lock(project_path):
            # operate on the project directory

    Raises RuntimeError if the project is already being operated on.
    '''
    lockfile = os.path.join(project_path, '.mkzforge.project.lock')
    lock_file = None
    lock_acquired = False
    try:
        os.makedirs(project_path, exist_ok=True)
        lock_file = open(lockfile, 'w')
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_acquired = True
        except (IOError, OSError):
            raise RuntimeError(
                f'Project is already being processed: {os.path.basename(project_path)}. '
                f'Please wait for the current operation to finish.'
            )
        lock_file.write(str(os.getpid()))
        lock_file.flush()
        log.info(f'Acquired project lock: {lockfile} (PID: {os.getpid()})')
        yield
    finally:
        if lock_file:
            if lock_acquired:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                    log.info(f'Released project lock: {lockfile}')
                except Exception as e:
                    log.warning(f'Error releasing project lock: {e}')
            try:
                lock_file.close()
            except Exception as e:
                log.warning(f'Error closing project lock file: {e}')
