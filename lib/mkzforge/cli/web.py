'''
CLI entrypoint module for the web service.
'''
import os
import signal
import cherrypy

from importlib import resources
from mkzforge import getLogger, webserv

log = getLogger(__name__)

# Config directives that MUST be present before the server is allowed to bind to a socket.
# `http_host` is required so OAuth redirect URIs are derived from trusted config rather than
# the client-supplied Host header (prevents Host-header injection / redirect manipulation).
REQUIRED_CONFIGS = [
    'http_host',
]

def validateRequiredConfigs(cfg: dict) -> None:
    '''
    Assert every directive in REQUIRED_CONFIGS is present and non-empty *before* we bind the
    socket. Fail fast with a clear error rather than discovering missing config at request time.
    Raises RuntimeError listing any missing directives.
    '''
    missing = [key for key in REQUIRED_CONFIGS if not cfg.get(key)]
    if missing:
        raise RuntimeError(
            'Refusing to start web server; missing required config directive(s): '
            f'{", ".join(missing)}. Set these in /etc/mkzforge/config.yml, '
            '~/.config/mkzforge/config.yml, or ./mkzforge.yml before serving.'
        )

def serveTheWeb(cfg: dict):
    '''
    Main entry point for 'mkzforge serve' command.
    Starts the CherryPy web server.
    '''
    # Validate required directives up-front, before binding to any socket.
    validateRequiredConfigs(cfg)

    # Get configuration
    workspace = os.path.abspath(cfg.get('workspace', os.getcwd()))
    http_port = cfg.get('http_port', int(os.getenv('HTTP_PORT', '9091')))
    os.chdir(workspace)

    # Ensure workspace exists
    os.makedirs(workspace, exist_ok=True)
    log.info(f'Workspace directory: {workspace}')

    # Determine webroot
    # Try importlib.resources first (for installed package)
    try:
        # For Python 3.9+, resources.files returns a Traversable
        default_webroot = str(resources.files('mkzforge').joinpath('../../web'))
    except (AttributeError, TypeError):
        # Fallback for development or older Python
        default_webroot = os.path.join(os.path.dirname(__file__), '../../web')

    webroot = os.path.abspath(cfg.get('webroot', default_webroot))
    cfg['webroot'] = webroot

    if not os.path.exists(webroot):
        log.error(f'Webroot directory not found: {webroot}')
        log.error('Please ensure web assets are installed or specify webroot in config')
        return 1

    log.info(f'Serving static files from: {webroot}')

    # Create handlers
    page_handler = webserv.PageHandlers(cfg)
    api_handler = webserv.ApiHandlers(cfg)

    # Mount handlers
    cherrypy.tree.mount(page_handler, '/', config={
        '/': {
            'tools.staticdir.on': True,
            'tools.staticdir.dir': webroot
        },
    })

    cherrypy.tree.mount(api_handler, '/api', config={
        '/': {
            'error_page.default': webserv.jsonify_error,
        },
    })

    # Server configuration
    cherrypy.config.update({
        'tools.sessions.on': False,
        'request.show_tracebacks': False,
        'server.socket_host': '0.0.0.0',
        'server.socket_port': http_port,
        'server.thread_pool': 50,
        'server.max_request_body_size': 5 * 1024 * 1024 * 1024,  # 5GB
        'server.socket_timeout': 600,
        'log.screen': True,
        'log.access_file': '',
        'log.error_file': ''
    })

    log.info(f'Starting mkzforge web server on http://0.0.0.0:{http_port}')
    log.info('Press Ctrl+C to stop')
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)

    try:
        cherrypy.engine.start()
        cherrypy.engine.block()
    except KeyboardInterrupt:
        log.info('Shutting down server...')
        cherrypy.engine.stop()

    return 0

