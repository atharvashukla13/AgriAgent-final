from flask import Flask, render_template, request, jsonify
import os
from agri_agent import AgriAgent, run_agent_from_structured_inputs, run_agent_from_text

app = Flask(__name__)

@app.route('/')
def index():
    """Main page with input form"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """API endpoint to analyze crop data"""
    try:
        data = request.get_json()
        
        # Extract parameters
        crop = data.get('crop', '').strip()
        soil_ph = data.get('soil_ph', '')
        soil_moisture = data.get('soil_moisture', '')
        n = data.get('n', '')
        p = data.get('p', '')
        k = data.get('k', '')
        
        # Validate inputs
        if not crop:
            return jsonify({'error': 'Crop name is required'}), 400
        
        # Convert to appropriate types
        try:
            soil_ph = float(soil_ph) if soil_ph else None
            soil_moisture = float(soil_moisture) if soil_moisture else None
            n = float(n) if n else None
            p = float(p) if p else None
            k = float(k) if k else None
        except ValueError:
            return jsonify({'error': 'Invalid numeric values'}), 400
        
        # Run analysis
        result = run_agent_from_structured_inputs(
            crop=crop,
            soil_type="",  # Not used in current implementation
            soil_ph=soil_ph,
            soil_moisture=soil_moisture,
            n=n,
            p=p,
            k=k
        )
        
        return jsonify({
            'success': True,
            'crop_name': result['crop_name'],
            'optimized_values': result['optimized_values'],
            'recommendations': result['remedies_text'],
            'input_data': {
                'crop': crop,
                'soil_ph': soil_ph,
                'soil_moisture': soil_moisture,
                'n': n,
                'p': p,
                'k': k
            }
        })
        
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    """API endpoint to analyze text input"""
    try:
        data = request.get_json()
        text_input = data.get('text', '').strip()
        
        if not text_input:
            return jsonify({'error': 'Text input is required'}), 400
        
        # Run analysis
        result = run_agent_from_text(text_input)
        
        return jsonify({
            'success': True,
            'crop_name': result['crop_name'],
            'optimized_values': result['optimized_values'],
            'recommendations': result['remedies_text'],
            'input_text': text_input
        })
        
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/crops')
def get_crops():
    """Get list of supported crops"""
    crops = [
        'rice', 'wheat', 'corn', 'potato', 'soybean', 
        'cotton', 'tomato', 'sugarcane', 'sunflower', 'barley'
    ]
    return jsonify({'crops': crops})

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("🌱 Starting Agri Agent Flask App...")
    print("📊 Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000)
