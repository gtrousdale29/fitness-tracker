#!/usr/bin/env python3
"""
FitTrack server - serves the app and proxies Anthropic API calls for food photo analysis.
Usage: python3 server.py
       ANTHROPIC_API_KEY=sk-... python3 server.py  (optional: pre-set key)
"""

import json
import os
import re
import base64
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse

PORT = 5173
DIR = os.path.dirname(os.path.abspath(__file__))


class FitTrackHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIR, **kwargs)

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    def do_POST(self):
        if self.path == "/api/analyze-food":
            self._handle_analyze_food()
        else:
            self.send_response(404)
            self.end_headers()

    def _handle_analyze_food(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))

        api_key = body.get("api_key") or os.environ.get("ANTHROPIC_API_KEY", "")
        image_data = body.get("image_data", "")
        image_type = body.get("image_type", "image/jpeg")
        context = body.get("context", "")

        if not api_key:
            return self._json_response(400, {"error": "No API key. Add it in Settings."})
        if not image_data:
            return self._json_response(400, {"error": "No image data provided."})

        prompt = (
            "Analyze this food image and estimate its nutritional content. "
        )
        if context:
            prompt += f"Additional context from the user: {context}. "
        prompt += (
            "Return ONLY a valid JSON object, no markdown, no extra text:\n"
            '{"name":"<food name>","description":"<brief description>",'
            '"calories":<number>,"protein":<grams>,"carbs":<grams>,"fat":<grams>,'
            '"serving_size":"<portion description>","confidence":"low|medium|high",'
            '"items":[{"name":"<item>","calories":<n>}]}'
        )

        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image_type,
                                "data": image_data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
            text = msg.content[0].text.strip()
            # Strip markdown fences if present
            text = re.sub(r"^```[a-z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text).strip()
            result = json.loads(text)
            self._json_response(200, result)
        except json.JSONDecodeError as e:
            self._json_response(500, {"error": f"Could not parse AI response: {e}"})
        except Exception as e:
            self._json_response(500, {"error": str(e)})

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json_response(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(f"  {fmt % args}")


if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", PORT), FitTrackHandler)
    import socket
    local_ip = socket.gethostbyname(socket.gethostname())
    print(f"\n🏋️  FitTrack running")
    print(f"   Local:   http://localhost:{PORT}")
    print(f"   Network: http://{local_ip}:{PORT}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
