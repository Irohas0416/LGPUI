#!/usr/bin/env python
"""
Focus Guard 后端启动脚本
监听所有接口 (0.0.0.0:8000) 而不仅仅是 localhost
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
        logger.info("🚀 启动 Focus Guard 后端服务器...")
        logger.info("监听地址: 0.0.0.0:8000")
        logger.info("可以从以下地址访问:")
        logger.info("  - HTTP: http://127.0.0.1:8000")
        logger.info("  - WebSocket: ws://127.0.0.1:8000/ws")
        logger.info("  - 健康检查: http://127.0.0.1:8000/health")
        logger.info("")
        
        uvicorn.run(
            "server:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        logger.info("\n✅ 服务器已停止")
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ 启动失败: {e}")
        sys.exit(1)

