"""backend/run.py"""
from app import create_app

app = create_app()

if __name__ == "__main__":
    print("\n🕵️  DeepFake Detection API")
    print("   http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
