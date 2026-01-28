#!/usr/bin/env python
"""
Focus Guard frontend HTTP server startup script
"""

import http.server
import socketserver
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class UTF8RequestHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP request handler with UTF-8 encoding support"""

    def end_headers(self):
        """Add UTF-8 character encoding to response headers"""
        # Add UTF-8 character encoding for HTML files
        if self.path.endswith('.html'):
            self.send_header('Content-Type', 'text/html; charset=utf-8')
        super().end_headers()

    def do_GET(self):
        """Handle GET requests"""
        # Default to index.html
        if self.path == '/':
            self.path = '/index.html'
        return super().do_GET()

    def log_message(self, format, *args):
        """Custom log format"""
        logger.info("%s - %s" % (self.address_string(), format % args))

if __name__ == "__main__":
    try:
        # Get script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(script_dir)

        # Check if index.html exists
        if not os.path.exists('index.html'):
            logger.error("Error: index.html file not found")
            logger.error(f"Current directory: {os.getcwd()}")
            sys.exit(1)

        host = "127.0.0.1"
        port = 8080

        Handler = UTF8RequestHandler

        # Prevent address already in use error
        socketserver.TCPServer.allow_reuse_address = True

        with socketserver.TCPServer((host, port), Handler) as httpd:
            logger.info(f"Frontend HTTP server started successfully")
            logger.info(f"Listening on: {host}:{port}")
            logger.info(f"Access URL: http://{host}:{port}")
            logger.info(f"Character encoding: UTF-8")
            logger.info(f"Press Ctrl+C to stop the server")
            logger.info("")

            httpd.serve_forever()
    except OSError as e:
        if "Address already in use" in str(e):
            logger.error(f"Port {port} is already in use, please close other programs or change port")
        else:
            logger.error(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\nServer stopped")
        sys.exit(0)
