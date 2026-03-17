import os, pickle, traceback
import numpy as np

try:
    from flask import Flask, request, jsonify, render_template
    from flask_cors import CORS
    USE_CORS = True
except ImportError:
    from flask import Flask, request, jsonify, render_template
    USE_CORS = False

app = Flask(__name__)
if USE_CORS:
    from flask_cors import CORS; CORS(app)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'power_model.pkl')
model_payload = None

def load_model():
    global model_payload
    if not os.path.exists(MODEL_PATH):
        print("WARNING: Model not found. Run  python train_model.py  first!")
        return
    with open(MODEL_PATH, 'rb') as f:
        model_payload = pickle.load(f)
    print(f"Model ready — R2={model_payload['r2']}  MAE={model_payload['mae']} mW")

load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if model_payload is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 503
    try:
        data = request.get_json(force=True)
        AND  = float(data.get('AND',  0))
        OR   = float(data.get('OR',   0))
        NAND = float(data.get('NAND', 0))
        NOR  = float(data.get('NOR',  0))
        INV  = float(data.get('INV',  0))
        DFF  = float(data.get('DFF',  0))
        inputs = float(data.get('IN', 0))
        outputs = float(data.get('OUT', 0))

        gate_sum = AND + INV + NOR + NAND + OR
        gate_sum = max(gate_sum, 1.0)
        gate_estimated = 0.6 * gate_sum
        dff_ratio = DFF / gate_estimated if gate_estimated != 0 else 0
        gate_complexity = gate_estimated + 8 * DFF

        features = np.array([[gate_estimated, gate_sum, DFF,
                              inputs, outputs,
                              dff_ratio, gate_complexity]])
        
        power = float(model_payload['model'].predict(features)[0])
        power = max(0.0, power)

        suggs = []
        if gate_estimated > 15000:
            suggs.append("🔴 HIGH CIRCUIT COMPLEXITY → Logic minimization, Resource sharing, Use LUT/ROM")
            ctype = 'High Complexity'
        elif gate_estimated > 5000:
            suggs.append("🟠 MODERATE COMPLEXITY → Optimize critical modules, Gate sizing")
            ctype = 'Moderate Complexity'
        else:
            suggs.append("🟢 LOW COMPLEXITY")
            ctype = 'Low Complexity'

        if dff_ratio > 0.4:
            suggs.append("🔴 VERY HIGH SEQUENTIAL POWER → Clock gating, Multi-bit flip-flops, Reduce pipeline depth")
            ctype += ' / Memory-Heavy'
        elif dff_ratio > 0.2:
            suggs.append("🟠 MODERATE DFF POWER → Selective clock gating")
        else:
            suggs.append("🟢 LOW SEQUENTIAL OVERHEAD")

        if inputs > 50:
            suggs.append("🔴 HIGH SWITCHING ACTIVITY → Input gating, Gray coding, Reduce glitches")
        elif inputs > 20:
            suggs.append("🟠 MODERATE SWITCHING")
        else:
            suggs.append("🟢 LOW SWITCHING")

        if NAND + NOR > AND + OR:
            suggs.append("🟢 GOOD NAND/NOR usage")
        else:
            suggs.append("🔴 Replace AND/OR with NAND/NOR")

        if gate_estimated > 8000 and inputs > 30:
            suggs.append("⚠ GLITCH POWER DETECTED → Balance path delays")

        avg_power = 0.231
        if power > 1.5 * avg_power:
            suggs.append("🔴 VERY HIGH POWER → redesign required")
        elif power > avg_power:
            suggs.append("🟠 ABOVE AVERAGE POWER")
        else:
            suggs.append("🟢 POWER EFFICIENT")

        reduction = 0
        if dff_ratio > 0.3: reduction += 20
        if gate_estimated > 10000: reduction += 15
        if inputs > 40: reduction += 10
        reduction = min(reduction, 50)
        suggs.append(f"📉 Estimated Power Reduction Potential: {reduction}%")

        return jsonify({
            'power'              : round(power, 6),
            'power_display'      : f"{power:.4f}",
            'r2'                 : model_payload['r2'],
            'mae'                 : model_payload['mae'],
            'n_circuits'         : model_payload['n_circuits'],
            'total_gates'        : int(gate_estimated + DFF),
            'dff_ratio'          : round(dff_ratio * 100, 2),
            'gate_complexity'    : round(gate_complexity, 1),
            'circuit_type'       : ctype,
            'feature_importances': {k: round(v*100,1) for k,v in model_payload['feature_importances'].items()},
            'suggestions'        : suggs
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    if model_payload is None:
        return jsonify({'status': 'not_loaded'}), 503
    return jsonify({
        'status': 'ready', 'r2': model_payload['r2'],
        'mae': model_payload['mae'], 'n_circuits': model_payload['n_circuits'],
        'algorithm': 'GradientBoostingRegressor',
        'validation': 'Leave-One-Out Cross Validation (LOOCV)'
    })

if __name__ == '__main__':
    print("\n" + "="*45)
    print("  VLSI PowerML → http://localhost:5000")
    print("="*45 + "\n")
    app.run(debug=True, port=5000)
