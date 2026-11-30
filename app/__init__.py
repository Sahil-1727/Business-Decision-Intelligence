import logging
import os
from pathlib import Path
from flask import Flask, jsonify
from sqlalchemy.exc import SQLAlchemyError
from .database import make_engine,DatabaseUnavailable
from .routes import api

def create_app(test_config=None):
    app=Flask(__name__,template_folder="templates",static_folder=str(Path(__file__).resolve().parent.parent/"public"/"static"),static_url_path="/static")
    app.config.from_mapping(DATA_DIR="data/processed/analytics",DATA_BACKEND=os.environ.get("DATA_BACKEND","file"),DATABASE_URL=os.environ.get("DATABASE_URL"))
    if test_config: app.config.update(test_config)
    logging.basicConfig(level=os.environ.get("LOG_LEVEL","INFO").upper())
    if app.config["DATA_BACKEND"] not in ("file","postgres"):
        raise ValueError("DATA_BACKEND must be either 'file' or 'postgres'.")
    app.extensions["bdi_engine"]=make_engine(app.config.get("DATABASE_URL")) if app.config["DATA_BACKEND"]=="postgres" else None
    app.register_blueprint(api, url_prefix="/api")
    @app.get("/")
    def dashboard():
        from flask import render_template
        return render_template("index.html")
    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({"error":"Resource not found"}),404
    @app.errorhandler(500)
    def internal_error(_error):
        app.logger.exception("Unhandled application error")
        return jsonify({"error":"Internal server error"}),500
    @app.errorhandler(DatabaseUnavailable)
    def database_unavailable(error):
        app.logger.error("Database request failed: %s",error)
        return jsonify({"error":str(error),"backend":"postgres"}),503
    @app.errorhandler(SQLAlchemyError)
    def database_error(_error):
        app.logger.exception("Database request failed")
        return jsonify({"error":"Database request failed","backend":app.config["DATA_BACKEND"]}),503
    return app
