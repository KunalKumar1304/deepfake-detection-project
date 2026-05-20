import os
import traceback
from flask import Blueprint, request, jsonify
from app.models.inference import predict_video

# Define the Blueprint for the detection routes
detection_bp = Blueprint('detection', __name__, url_prefix='/api/detection')

@detection_bp.route('/analyze', methods=['POST'])
def analyze():
    try:
        # 1. Check if the request has the file part
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400
        
        file = request.files['file']
        
        # 2. Check if a file was actually selected
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        # 3. Securely save the file temporarily
        # Navigate from backend/app/routes/ to backend/temp/
        current_dir = os.path.dirname(__file__)
        temp_dir = os.path.abspath(os.path.join(current_dir, '..', '..', 'temp'))
        os.makedirs(temp_dir, exist_ok=True)
        
        filepath = os.path.join(temp_dir, file.filename)
        file.save(filepath)

        # 4. Run the deep learning inference
        print(f"\n--- Starting prediction for: {file.filename} ---")
        result = predict_video(filepath)
        print(f"--- Prediction complete ---\n")

        # 5. Clean up the temporary file to save disk space
        if os.path.exists(filepath):
             os.remove(filepath)

        # 6. Return the success payload to the React frontend
        return jsonify(result), 200

    except Exception as e:
        # =================================================================
        # THIS IS THE CRITICAL PART: Print the full traceback to the console
        # =================================================================
        print("\n" + "="*60)
        print("💥 CRITICAL CRASH IN /api/detection/analyze 💥")
        traceback.print_exc() 
        print("="*60 + "\n")
        
        # Return the error to the frontend so the UI doesn't spin forever
        return jsonify({"error": str(e)}), 500