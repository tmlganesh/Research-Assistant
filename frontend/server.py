"""
Simple HTTP server to serve the HTML frontend
"""
import http.server
import socketserver
import os
from pathlib import Path

PORT = 3000

class MyHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)
    
    def end_headers(self):
        # Add CORS headers
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

if __name__ == "__main__":
    with socketserver.TCPServer(("", PORT), MyHandler) as httpd:
        print(f"🌐 Frontend server running at http://localhost:{PORT}")
        print("📱 Open your browser and go to http://localhost:3000")
        httpd.serve_forever()
