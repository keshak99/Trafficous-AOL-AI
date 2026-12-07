"""
run.py — jalankan server Trafficous
Usage:  python run.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from app import app

if __name__ == "__main__":
    print("=" * 55)
    print("  Trafficous — http://localhost:5000")
    print("=" * 55)
    app.run(debug=True, port=5000, use_reloader=False)
