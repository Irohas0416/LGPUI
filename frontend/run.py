#!/usr/bin/env python
"""
Focus Guard 前端 HTTP 服务器启动脚本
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
    """支持 UTF-8 编码的 HTTP 请求处理器"""
    
    def end_headers(self):
        """在响应头中添加 UTF-8 字符编码"""
        # 为 HTML 文件添加 UTF-8 字符编码
        if self.path.endswith('.html'):
            self.send_header('Content-Type', 'text/html; charset=utf-8')
        super().end_headers()
    
    def do_GET(self):
        """处理 GET 请求"""
        # 默认返回 index.html
        if self.path == '/':
            self.path = '/index.html'
        return super().do_GET()
    
    def log_message(self, format, *args):
        """自定义日志格式"""
        logger.info("%s - %s" % (self.address_string(), format % args))

if __name__ == "__main__":
    try:
        # 获取脚本所在目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(script_dir)
        
        # 检查 index.html 是否存在
        if not os.path.exists('index.html'):
            logger.error("错误: 找不到 index.html 文件")
            logger.error(f"当前目录: {os.getcwd()}")
            sys.exit(1)
        
        host = "127.0.0.1"
        port = 8080
        
        Handler = UTF8RequestHandler
        
        # 防止地址已在使用的错误
        socketserver.TCPServer.allow_reuse_address = True
        
        with socketserver.TCPServer((host, port), Handler) as httpd:
            logger.info(f"✅ 前端 HTTP 服务器启动成功")
            logger.info(f"监听地址: {host}:{port}")
            logger.info(f"访问地址: http://{host}:{port}")
            logger.info(f"字符编码: UTF-8")
            logger.info(f"按 Ctrl+C 停止服务器")
            logger.info("")
            
            httpd.serve_forever()
    except OSError as e:
        if "Address already in use" in str(e):
            logger.error(f"❌ 端口 {port} 已被占用，请先关闭其他程序或更换端口")
        else:
            logger.error(f"❌ 错误: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ 错误: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("\n✅ 服务器已停止")
        sys.exit(0)
