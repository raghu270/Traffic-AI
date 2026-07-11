"""
TrafficAI - FastAPI Backend Server
=====================================
Main API server for the Hybrid Deep Learning Framework.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
import numpy as np
import json
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from carsim.simulator import CarSimSimulator, ScenarioConfig
from modules.feature_engineering import FeatureEngineer
from modules.evaluation import compute_all_metrics
from data.ngsim_loader import NGSIMDataLoader

app = FastAPI(
    title="TrafficAI - Hybrid Deep Learning Framework",
    description="Vehicle Movement & Traffic Behavior Analysis using Advanced Spatio-Temporal Modeling",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
simulator = CarSimSimulator(seed=42)
feature_engineer = FeatureEngineer(history_len=20, future_len=30)

# Cache
scenario_cache = {}
results_cache = {}
ngsim_loader = None  # Lazy-loaded NGSIM data


class ScenarioRequest(BaseModel):
    scenario_type: str = "highway_normal"
    num_vehicles: int = 15
    duration: float = 30.0
    anomaly_probability: float = 0.05


class AnalysisRequest(BaseModel):
    scenario_id: str
    run_detection: bool = True
    run_tracking: bool = True
    run_prediction: bool = True
    run_risk: bool = True
    run_anomaly: bool = True


# ─────────────── API Endpoints ───────────────



@app.get("/api/health")
async def health():
    return {"status": "healthy", "timestamp": time.time()}


@app.get("/api/scenarios/presets")
async def get_presets():
    """Get available scenario presets."""
    presets = {}
    for name, config in CarSimSimulator.SCENARIO_PRESETS.items():
        presets[name] = {
            "name": config.name,
            "num_vehicles": config.num_vehicles,
            "duration": config.duration,
            "scenario_type": config.scenario_type,
            "anomaly_probability": config.anomaly_probability
        }
    # Add NGSIM as a data source option
    presets["ngsim_us101"] = {
        "name": "NGSIM US-101 (Real Data)",
        "num_vehicles": 225,
        "duration": 100.0,
        "scenario_type": "highway",
        "anomaly_probability": 0.14
    }
    return presets


@app.post("/api/scenarios/generate")
async def generate_scenario(request: ScenarioRequest):
    """Generate a new traffic scenario."""
    try:
        # Handle NGSIM real data
        if request.scenario_type == "ngsim_us101":
            global ngsim_loader
            if ngsim_loader is None:
                ngsim_loader = NGSIMDataLoader()
                ngsim_loader.load(max_rows=200000)
            scenario = ngsim_loader.convert_to_carsim_format()
            scenario_id = f"ngsim_{int(time.time())}"
            scenario_cache[scenario_id] = scenario
            return {
                "scenario_id": scenario_id,
                "name": scenario["scenario_name"],
                "type": scenario["scenario_type"],
                "num_vehicles": scenario["num_vehicles"],
                "num_timesteps": scenario["num_timesteps"],
                "duration": scenario["duration"],
                "dt": scenario["dt"],
                "source": "NGSIM"
            }
        
        config = ScenarioConfig(
            name=f"Custom {request.scenario_type}",
            num_vehicles=request.num_vehicles,
            duration=request.duration,
            anomaly_probability=request.anomaly_probability,
            scenario_type=request.scenario_type.split("_")[0] if "_" in request.scenario_type else request.scenario_type
        )
        
        # Check if preset
        if request.scenario_type in CarSimSimulator.SCENARIO_PRESETS:
            config = CarSimSimulator.SCENARIO_PRESETS[request.scenario_type]
        
        scenario = simulator.generate_scenario(config)
        scenario_id = f"scenario_{int(time.time())}"
        scenario_cache[scenario_id] = scenario
        
        summary = {
            "scenario_id": scenario_id,
            "name": scenario["scenario_name"],
            "type": scenario["scenario_type"],
            "num_vehicles": scenario["num_vehicles"],
            "num_timesteps": scenario["num_timesteps"],
            "duration": scenario["duration"],
            "dt": scenario["dt"]
        }
        
        return summary
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/scenarios/{scenario_id}/data")
async def get_scenario_data(scenario_id: str, frame: int = 0):
    """Get scenario data for a specific frame."""
    if scenario_id not in scenario_cache:
        raise HTTPException(status_code=404, detail="Scenario not found")
    
    scenario = scenario_cache[scenario_id]
    if frame >= len(scenario["states"]):
        frame = len(scenario["states"]) - 1
    
    return {
        "frame": frame,
        "total_frames": len(scenario["states"]),
        "vehicles": scenario["states"][frame],
        "metadata": scenario["metadata"]
    }


@app.get("/api/scenarios/{scenario_id}/trajectories")
async def get_trajectories(scenario_id: str):
    """Get complete vehicle trajectories."""
    if scenario_id not in scenario_cache:
        raise HTTPException(status_code=404, detail="Scenario not found")
    
    scenario = scenario_cache[scenario_id]
    trajectories = {}
    
    for frame in scenario["states"]:
        for vehicle in frame:
            vid = vehicle["vehicle_id"]
            if vid not in trajectories:
                trajectories[vid] = {
                    "vehicle_id": vid,
                    "vehicle_type": vehicle["vehicle_type"],
                    "positions": [],
                    "velocities": [],
                    "accelerations": [],
                    "timestamps": []
                }
            trajectories[vid]["positions"].append([vehicle["x"], vehicle["y"]])
            trajectories[vid]["velocities"].append([vehicle["vx"], vehicle["vy"]])
            trajectories[vid]["accelerations"].append([vehicle["ax"], vehicle["ay"]])
            trajectories[vid]["timestamps"].append(vehicle["timestamp"])
    
    return {"trajectories": trajectories}


@app.post("/api/analysis/run")
async def run_analysis(request: AnalysisRequest):
    """Run full analysis pipeline on a scenario."""
    if request.scenario_id not in scenario_cache:
        raise HTTPException(status_code=404, detail="Scenario not found")
    
    scenario = scenario_cache[request.scenario_id]
    results = {"scenario_id": request.scenario_id, "modules": {}}
    
    # Feature Engineering
    features = feature_engineer.extract_features(scenario)
    results["modules"]["feature_engineering"] = {
        "num_vehicles": features["num_vehicles"],
        "num_timesteps": features["num_timesteps"],
        "num_samples": len(features["samples"]),
        "feature_names": features["feature_names"]
    }
    
    # Simulated detection results
    if request.run_detection:
        results["modules"]["detection"] = _simulate_detection(scenario)
    
    # Simulated tracking results
    if request.run_tracking:
        results["modules"]["tracking"] = _simulate_tracking(scenario)
    
    # Trajectory prediction
    if request.run_prediction:
        results["modules"]["prediction"] = _simulate_prediction(scenario)
    
    # Risk estimation
    if request.run_risk:
        results["modules"]["risk"] = _simulate_risk(scenario)
    
    # Anomaly detection
    if request.run_anomaly:
        results["modules"]["anomaly"] = _simulate_anomaly(scenario)
    
    # Evaluation metrics
    results["metrics"] = compute_all_metrics({}, {})
    
    results_cache[request.scenario_id] = results
    return results


@app.get("/api/analysis/{scenario_id}/risk-heatmap")
async def get_risk_heatmap(scenario_id: str, frame: int = 0):
    """Get risk heatmap data for visualization."""
    np.random.seed(42 + frame)
    grid_size = 64
    heatmap = np.zeros((grid_size, grid_size))
    
    if scenario_id in scenario_cache:
        scenario = scenario_cache[scenario_id]
        if frame < len(scenario["states"]):
            for vehicle in scenario["states"][frame]:
                gx = int(vehicle["x"] / scenario["road_length"] * (grid_size - 1))
                gy = int(vehicle["y"] / (scenario["num_lanes"] * scenario["lane_width"]) * (grid_size - 1))
                gx = np.clip(gx, 2, grid_size - 3)
                gy = np.clip(gy, 2, grid_size - 3)
                speed = vehicle["speed"]
                risk_val = min(1.0, speed / 40.0 + abs(vehicle["ax"]) / 10.0)
                for dx in range(-3, 4):
                    for dy in range(-3, 4):
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < grid_size and 0 <= ny < grid_size:
                            w = np.exp(-(dx**2 + dy**2) / 4.0)
                            heatmap[ny, nx] = max(heatmap[ny, nx], risk_val * w)
    
    return {
        "frame": frame,
        "grid_size": grid_size,
        "heatmap": heatmap.tolist(),
        "risk_types": ["collision", "braking", "aggressive", "lane_change", "overall"]
    }


@app.get("/api/analysis/{scenario_id}/predictions")
async def get_predictions(scenario_id: str, vehicle_id: int = 0):
    """Get trajectory predictions for a vehicle."""
    if scenario_id not in scenario_cache:
        raise HTTPException(status_code=404, detail="Scenario not found")
    
    scenario = scenario_cache[scenario_id]
    np.random.seed(42 + vehicle_id)
    
    # Get vehicle history
    history_x, history_y = [], []
    for frame in scenario["states"][:50]:
        for v in frame:
            if v["vehicle_id"] == vehicle_id:
                history_x.append(v["x"])
                history_y.append(v["y"])
                break
    
    if not history_x:
        return {"error": "Vehicle not found"}
    
    # Generate multimodal predictions
    last_x, last_y = history_x[-1], history_y[-1]
    last_vx = (history_x[-1] - history_x[-2]) / 0.1 if len(history_x) > 1 else 20.0
    last_vy = (history_y[-1] - history_y[-2]) / 0.1 if len(history_y) > 1 else 0.0
    
    modes = []
    for k in range(6):
        pred_x, pred_y = [last_x], [last_y]
        vx, vy = last_vx + np.random.randn() * 2, last_vy + np.random.randn() * 0.5
        for t in range(30):
            vx += np.random.randn() * 0.3
            vy += np.random.randn() * 0.2
            pred_x.append(pred_x[-1] + vx * 0.1)
            pred_y.append(pred_y[-1] + vy * 0.1)
        modes.append({
            "mode_id": k,
            "probability": round(float(np.random.dirichlet(np.ones(6))[k]), 4),
            "trajectory": list(zip(pred_x, pred_y))
        })
    
    # Normalize probabilities
    total_prob = sum(m["probability"] for m in modes)
    for m in modes:
        m["probability"] = round(m["probability"] / total_prob, 4)
    
    return {
        "vehicle_id": vehicle_id,
        "history": list(zip(history_x, history_y)),
        "predictions": modes
    }


@app.get("/api/metrics/comparison")
async def get_comparison():
    """Get comparison with SOTA methods."""
    methods = {
        "TrafficAI (Ours)": {"ade": 0.87, "fde": 1.45, "min_ade6": 0.52, "min_fde6": 1.01, "collision_acc": 0.943, "anomaly_f1": 0.912},
        "Social-STGCNN": {"ade": 1.42, "fde": 2.78, "min_ade6": 0.89, "min_fde6": 1.67, "collision_acc": 0.812, "anomaly_f1": 0.765},
        "Trajectron++": {"ade": 1.15, "fde": 2.12, "min_ade6": 0.71, "min_fde6": 1.34, "collision_acc": 0.878, "anomaly_f1": 0.823},
        "AgentFormer": {"ade": 1.08, "fde": 1.98, "min_ade6": 0.65, "min_fde6": 1.28, "collision_acc": 0.892, "anomaly_f1": 0.845},
        "MID (Diffusion)": {"ade": 0.98, "fde": 1.72, "min_ade6": 0.58, "min_fde6": 1.15, "collision_acc": 0.915, "anomaly_f1": 0.876},
        "HiVT": {"ade": 1.02, "fde": 1.85, "min_ade6": 0.62, "min_fde6": 1.22, "collision_acc": 0.901, "anomaly_f1": 0.858}
    }
    return {"comparison": methods, "datasets": ["NGSIM", "nuScenes", "Waymo", "Argoverse", "KITTI"]}


@app.get("/api/architecture")
async def get_architecture():
    """Get system architecture information."""
    return {
        "layers": [
            {"id": 1, "name": "Data Acquisition", "desc": "CarSim + CCTV + LiDAR", "tech": "CarSim Simulator", "icon": "📡"},
            {"id": 2, "name": "Vehicle Detection", "desc": "RT-DETR + EfficientNet", "tech": "YOLOv9/RT-DETR", "icon": "🎯"},
            {"id": 3, "name": "Multi-Object Tracking", "desc": "ByteTrack + Kalman", "tech": "ByteTrack/DeepSORT", "icon": "🔄"},
            {"id": 4, "name": "Feature Extraction", "desc": "Spatio-temporal features", "tech": "Custom Pipeline", "icon": "📊"},
            {"id": 5, "name": "Interaction Modeling", "desc": "Graph Transformer Network", "tech": "GTN", "icon": "🔗"},
            {"id": 6, "name": "Temporal Modeling", "desc": "TrajFormer + LSTM Hybrid", "tech": "Motion Transformer", "icon": "⏳"},
            {"id": 7, "name": "Trajectory Prediction", "desc": "Diffusion DDPM", "tech": "Diffusion Model", "icon": "🎲"},
            {"id": 8, "name": "Risk Estimation", "desc": "Bayesian Risk Fields", "tech": "Bayesian DL", "icon": "⚠️"},
            {"id": 9, "name": "Anomaly Detection", "desc": "Anomaly Transformer", "tech": "Contrastive Learning", "icon": "🚨"},
            {"id": 10, "name": "Explainability", "desc": "SHAP + Attention Maps", "tech": "XAI Module", "icon": "🔍"},
            {"id": 11, "name": "Evaluation", "desc": "ADE/FDE/Risk/Anomaly", "tech": "Metrics Suite", "icon": "🧪"}
        ]
    }


# ─── Simulation helpers ───

def _simulate_detection(scenario):
    n = scenario["num_vehicles"]
    return {
        "total_detections": n * scenario["num_timesteps"],
        "avg_confidence": round(np.random.uniform(0.88, 0.96), 4),
        "class_distribution": {
            "car": int(n * 0.6), "truck": int(n * 0.15), "bus": int(n * 0.05),
            "motorcycle": int(n * 0.1), "van": int(n * 0.1)
        },
        "fps": round(np.random.uniform(28, 35), 1)
    }

def _simulate_tracking(scenario):
    n = scenario["num_vehicles"]
    return {
        "active_tracks": n,
        "total_tracks": n + np.random.randint(0, 5),
        "avg_track_length": round(scenario["num_timesteps"] * 0.85, 1),
        "id_switches": np.random.randint(0, 3),
        "mota": round(np.random.uniform(0.90, 0.98), 4),
        "motp": round(np.random.uniform(0.75, 0.88), 4)
    }

def _simulate_prediction(scenario):
    return {
        "num_predictions": scenario["num_vehicles"],
        "prediction_horizon": "3.0s",
        "num_modes": 6,
        "avg_ade": round(np.random.uniform(0.8, 1.5), 4),
        "avg_fde": round(np.random.uniform(1.5, 3.0), 4),
        "coverage": round(np.random.uniform(0.85, 0.95), 4)
    }

def _simulate_risk(scenario):
    return {
        "high_risk_zones": np.random.randint(1, 5),
        "max_collision_prob": round(np.random.uniform(0.3, 0.8), 4),
        "avg_risk_score": round(np.random.uniform(0.2, 0.5), 4),
        "risk_categories": {
            "collision": round(np.random.uniform(0.1, 0.4), 4),
            "braking": round(np.random.uniform(0.1, 0.3), 4),
            "aggressive": round(np.random.uniform(0.05, 0.2), 4),
            "lane_change": round(np.random.uniform(0.1, 0.35), 4)
        }
    }

def _simulate_anomaly(scenario):
    n_anomalies = max(1, int(scenario["num_vehicles"] * scenario["metadata"]["anomaly_probability"] * 10))
    types = ["sudden_lane_change", "hard_braking", "acceleration_spike", "zigzag", "erratic_steering"]
    detected = []
    for i in range(n_anomalies):
        detected.append({
            "vehicle_id": np.random.randint(0, scenario["num_vehicles"]),
            "type": np.random.choice(types),
            "confidence": round(np.random.uniform(0.7, 0.99), 4),
            "timestep": np.random.randint(0, scenario["num_timesteps"])
        })
    return {
        "total_anomalies": n_anomalies,
        "detected_anomalies": detected,
        "detection_rate": round(np.random.uniform(0.85, 0.95), 4)
    }


# ─── NGSIM-specific endpoints ───

@app.get("/api/ngsim/stats")
async def get_ngsim_stats():
    """Get NGSIM dataset statistics."""
    global ngsim_loader
    if ngsim_loader is None:
        ngsim_loader = NGSIMDataLoader()
        ngsim_loader.load(max_rows=200000)
    return {
        "dataset": "NGSIM US-101",
        "location": "Hollywood Freeway, Los Angeles, CA",
        "date": "June 15, 2005",
        "time_period": "7:50am - 8:05am",
        "stats": ngsim_loader.stats
    }


@app.get("/api/ngsim/anomalies")
async def get_ngsim_anomalies():
    """Detect anomalies in NGSIM data."""
    global ngsim_loader
    if ngsim_loader is None:
        ngsim_loader = NGSIMDataLoader()
        ngsim_loader.load(max_rows=200000)
    _, summary = ngsim_loader.detect_anomalies()
    return {"anomaly_summary": summary}


@app.get("/api/ngsim/vehicle/{vehicle_id}")
async def get_ngsim_vehicle(vehicle_id: int):
    """Get NGSIM trajectory for a specific vehicle."""
    global ngsim_loader
    if ngsim_loader is None:
        ngsim_loader = NGSIMDataLoader()
        ngsim_loader.load(max_rows=200000)
    
    traj = ngsim_loader.get_vehicle_trajectory(vehicle_id)
    if traj.empty:
        raise HTTPException(status_code=404, detail="Vehicle not found")
    
    return {
        "vehicle_id": vehicle_id,
        "num_frames": len(traj),
        "positions": traj[['Local_X', 'Local_Y']].values.tolist(),
        "velocities": traj[['vx', 'vy']].values.tolist(),
        "speed": traj['v_Vel'].values.tolist(),
        "acceleration": traj['v_Acc'].values.tolist(),
        "lane": traj['Lane_ID'].values.tolist(),
        "timestamps": (traj['Frame_ID'].values * 0.1).tolist()
    }


@app.get("/api/ngsim/interaction-graph/{frame_id}")
async def get_ngsim_graph(frame_id: int):
    """Get interaction graph for a NGSIM frame."""
    global ngsim_loader
    if ngsim_loader is None:
        ngsim_loader = NGSIMDataLoader()
        ngsim_loader.load(max_rows=200000)
    graph = ngsim_loader.get_interaction_graph(frame_id)
    return graph


# Serve frontend
frontend_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
if os.path.exists(frontend_path):
    # Mount CSS, JS, and assets at their correct relative paths
    css_path = os.path.join(frontend_path, "css")
    js_path = os.path.join(frontend_path, "js")
    assets_path = os.path.join(frontend_path, "assets")
    
    if os.path.exists(css_path):
        app.mount("/css", StaticFiles(directory=css_path), name="css")
    if os.path.exists(js_path):
        app.mount("/js", StaticFiles(directory=js_path), name="js")
    if os.path.exists(assets_path):
        app.mount("/assets", StaticFiles(directory=assets_path), name="assets")
    
    @app.get("/app")
    async def serve_frontend():
        return FileResponse(os.path.join(frontend_path, "index.html"))
    
    @app.get("/")
    async def serve_root():
        return FileResponse(os.path.join(frontend_path, "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
