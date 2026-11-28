"""Run pip install aimnet, then python server.py beside index.html."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import math
from aimnet.calculators import AIMNet2Calculator

model = AIMNet2Calculator("aimnet2-2025")
def evaluate(coords, forces=False):
    return model(dict(coord=coords, numbers=[8, 1, 1]*(len(coords)//3), charge=0.0), forces=forces)

angle = math.radians(104.5)
reference = evaluate([[0,0,0],[.958,0,0],[.958*math.cos(angle),.958*math.sin(angle),0]])["energy"].item()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(Path(__file__).with_name("index.html").read_bytes())

    def do_POST(self):
        if self.path != "/predict":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError()
            waters = json.loads(self.rfile.read(length))
            if not 1 <= len(waters) <= 3 or any(len(m)!=3 for m in waters):
                raise ValueError()
            coords = []
            for m in waters:
                for xy in m:
                    if len(xy)!=2 or not all(isinstance(x,(float,int)) and math.isfinite(x) and abs(x)<100 for x in xy):
                        raise ValueError()
                    coords.append([*xy,0.0])
        except (ValueError, TypeError, KeyError):
            return self.send_error(400)
        try:
            result = evaluate(coords, True)
            data = json.dumps(dict(energy=result["energy"].item()-len(waters)*reference,
                                   forces=result["forces"].reshape(-1,3).detach().cpu().tolist()), allow_nan=False)
        except Exception:
            return self.send_error(503, "Model evaluation failed")
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(data.encode())

if __name__ == "__main__":
    print("Open http://127.0.0.1:8765")
    HTTPServer(("127.0.0.1",8765), Handler).serve_forever()
