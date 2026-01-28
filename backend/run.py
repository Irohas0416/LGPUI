#!/usr/bin/env python
"""
Focus Guard backend startup script
Listens on all interfaces (0.0.0.0:8000) not just localhost
"""

import uvicorn
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    try:
        logger.info("Starting Focus Guard backend server...")
        logger.info("Listening on: 0.0.0.0:8000")
        logger.info("Can be accessed from:")
        logger.info("  - HTTP: http://127.0.0.1:8000")
        logger.info("  - WebSocket: ws://127.0.0.1:8000/ws")
        logger.info("  - Health check: http://127.0.0.1:8000/health")
        logger.info("")

        uvicorn.run(
            "server:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        logger.info("\nServer stopped")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        sys.exit(1)

