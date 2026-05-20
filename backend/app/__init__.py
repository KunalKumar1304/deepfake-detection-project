"""backend/app/__init__.py"""
from flask import Flask
from flask_cors import CORS


def create_app():
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    from .routes.detection import detection_bp
    from .routes.history import history_bp
    from .routes.stats import stats_bp

    app.register_blueprint(detection_bp, url_prefix="/api/detection")
    app.register_blueprint(history_bp,   url_prefix="/api/history")
    app.register_blueprint(stats_bp,     url_prefix="/api/stats")

    return app
