"""
CarSim Synthetic Data Simulator
=================================
Generates realistic traffic simulation data mimicking CarSim output.
Produces vehicle trajectories, kinematics, and scenario data for
training and evaluation of the TrafficAI framework.
"""

import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field, asdict
import math
import random


@dataclass
class VehicleState:
    """State of a single vehicle at a timestep."""
    vehicle_id: int
    timestamp: float
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float
    heading: float
    speed: float
    lane_id: int
    vehicle_type: str
    yaw_rate: float = 0.0
    steering_angle: float = 0.0


@dataclass
class ScenarioConfig:
    """Configuration for a traffic scenario."""
    name: str
    num_vehicles: int
    duration: float          # seconds
    dt: float = 0.1          # timestep
    road_length: float = 500.0
    num_lanes: int = 3
    lane_width: float = 3.7
    speed_limit: float = 30.0  # m/s (~108 km/h)
    anomaly_probability: float = 0.05
    scenario_type: str = 'highway'  # highway, intersection, urban


class CarSimSimulator:
    """
    Synthetic traffic data generator mimicking CarSim output.
    
    Generates realistic multi-agent traffic scenarios including:
    - Highway driving with lane changes
    - Intersection scenarios
    - Abnormal behavior events
    - Multi-vehicle interactions
    """
    
    VEHICLE_TYPES = ['car', 'truck', 'bus', 'motorcycle', 'van']
    
    SCENARIO_PRESETS = {
        'highway_normal': ScenarioConfig(
            name='Highway Normal Flow', num_vehicles=15, duration=30.0,
            scenario_type='highway', anomaly_probability=0.0
        ),
        'highway_dense': ScenarioConfig(
            name='Highway Dense Traffic', num_vehicles=25, duration=30.0,
            scenario_type='highway', anomaly_probability=0.02
        ),
        'highway_anomaly': ScenarioConfig(
            name='Highway with Anomalies', num_vehicles=20, duration=30.0,
            scenario_type='highway', anomaly_probability=0.1
        ),
        'intersection': ScenarioConfig(
            name='Urban Intersection', num_vehicles=12, duration=20.0,
            scenario_type='intersection', anomaly_probability=0.05
        ),
        'urban_mixed': ScenarioConfig(
            name='Urban Mixed Traffic', num_vehicles=18, duration=25.0,
            scenario_type='urban', anomaly_probability=0.08
        ),
        'emergency_scenario': ScenarioConfig(
            name='Emergency Vehicle Scenario', num_vehicles=15, duration=20.0,
            scenario_type='highway', anomaly_probability=0.15
        )
    }
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
    
    def generate_scenario(self, config: ScenarioConfig) -> Dict:
        """Generate complete scenario data."""
        if config.scenario_type == 'highway':
            return self._generate_highway(config)
        elif config.scenario_type == 'intersection':
            return self._generate_intersection(config)
        else:
            return self._generate_urban(config)
    
    def _generate_highway(self, config: ScenarioConfig) -> Dict:
        """Generate highway driving scenario."""
        timesteps = int(config.duration / config.dt)
        all_states = []
        
        # Initialize vehicles
        vehicles = []
        for i in range(config.num_vehicles):
            lane = np.random.randint(0, config.num_lanes)
            vtype = np.random.choice(self.VEHICLE_TYPES, p=[0.6, 0.15, 0.05, 0.1, 0.1])
            base_speed = config.speed_limit * (0.7 + 0.3 * np.random.rand())
            if vtype == 'truck':
                base_speed *= 0.8
            vehicles.append({
                'id': i,
                'x': np.random.uniform(0, config.road_length),
                'y': lane * config.lane_width + config.lane_width / 2,
                'vx': base_speed + np.random.randn() * 2,
                'vy': 0.0,
                'ax': 0.0,
                'ay': 0.0,
                'heading': 0.0,
                'lane': lane,
                'type': vtype,
                'target_speed': base_speed,
                'lane_change_timer': 0,
                'is_anomalous': False,
                'anomaly_type': None,
                'yaw_rate': 0.0
            })
        
        # Simulate
        for t in range(timesteps):
            time = t * config.dt
            frame_states = []
            
            for v in vehicles:
                # Trigger anomaly
                if np.random.rand() < config.anomaly_probability and not v['is_anomalous']:
                    v['is_anomalous'] = True
                    v['anomaly_type'] = np.random.choice([
                        'sudden_lane_change', 'hard_braking', 'acceleration_spike',
                        'zigzag', 'erratic_steering'
                    ])
                    v['anomaly_duration'] = np.random.randint(10, 50)
                
                # Update dynamics
                if v['is_anomalous'] and v.get('anomaly_duration', 0) > 0:
                    v = self._apply_anomaly(v, config)
                    v['anomaly_duration'] -= 1
                    if v['anomaly_duration'] <= 0:
                        v['is_anomalous'] = False
                else:
                    v = self._apply_normal_dynamics(v, config, vehicles)
                
                # Update position
                v['x'] += v['vx'] * config.dt
                v['y'] += v['vy'] * config.dt
                v['vx'] += v['ax'] * config.dt
                v['vy'] += v['ay'] * config.dt
                
                # Wrap around road
                if v['x'] > config.road_length:
                    v['x'] -= config.road_length
                elif v['x'] < 0:
                    v['x'] += config.road_length
                
                # Clamp lane bounds
                v['y'] = np.clip(v['y'], 0.5, (config.num_lanes - 0.5) * config.lane_width)
                v['heading'] = np.arctan2(v['vy'], v['vx'] + 1e-6)
                speed = np.sqrt(v['vx']**2 + v['vy']**2)
                
                state = VehicleState(
                    vehicle_id=v['id'], timestamp=time,
                    x=v['x'], y=v['y'], vx=v['vx'], vy=v['vy'],
                    ax=v['ax'], ay=v['ay'], heading=v['heading'],
                    speed=speed, lane_id=int(v['y'] / config.lane_width),
                    vehicle_type=v['type'], yaw_rate=v['yaw_rate']
                )
                frame_states.append(asdict(state))
            
            all_states.append(frame_states)
        
        return {
            'scenario_name': config.name,
            'scenario_type': config.scenario_type,
            'num_vehicles': config.num_vehicles,
            'num_timesteps': timesteps,
            'dt': config.dt,
            'duration': config.duration,
            'road_length': config.road_length,
            'num_lanes': config.num_lanes,
            'lane_width': config.lane_width,
            'states': all_states,
            'metadata': {
                'speed_limit': config.speed_limit,
                'anomaly_probability': config.anomaly_probability
            }
        }
    
    def _generate_intersection(self, config: ScenarioConfig) -> Dict:
        """Generate intersection scenario (simplified as highway with stops)."""
        config_copy = ScenarioConfig(
            name=config.name, num_vehicles=config.num_vehicles,
            duration=config.duration, dt=config.dt,
            road_length=200.0, num_lanes=2,
            speed_limit=15.0, anomaly_probability=config.anomaly_probability,
            scenario_type='intersection'
        )
        return self._generate_highway(config_copy)
    
    def _generate_urban(self, config: ScenarioConfig) -> Dict:
        """Generate urban scenario."""
        config_copy = ScenarioConfig(
            name=config.name, num_vehicles=config.num_vehicles,
            duration=config.duration, dt=config.dt,
            road_length=300.0, num_lanes=2,
            speed_limit=13.9, anomaly_probability=config.anomaly_probability,
            scenario_type='urban'
        )
        return self._generate_highway(config_copy)
    
    def _apply_normal_dynamics(self, v: Dict, config: ScenarioConfig, 
                                vehicles: List[Dict]) -> Dict:
        """Normal driving behavior with car-following."""
        # Speed control
        speed_diff = v['target_speed'] - v['vx']
        v['ax'] = np.clip(speed_diff * 0.5 + np.random.randn() * 0.3, -3, 3)
        
        # Lane keeping
        target_y = v['lane'] * config.lane_width + config.lane_width / 2
        v['ay'] = (target_y - v['y']) * 2.0 + np.random.randn() * 0.1
        v['ay'] = np.clip(v['ay'], -1, 1)
        
        # Random lane change
        if v['lane_change_timer'] <= 0 and np.random.rand() < 0.002:
            new_lane = v['lane'] + np.random.choice([-1, 1])
            if 0 <= new_lane < config.num_lanes:
                v['lane'] = new_lane
                v['lane_change_timer'] = 30
        v['lane_change_timer'] = max(0, v['lane_change_timer'] - 1)
        
        # Car following (IDM-inspired)
        for other in vehicles:
            if other['id'] != v['id']:
                dx = other['x'] - v['x']
                dy = other['y'] - v['y']
                dist = np.sqrt(dx**2 + dy**2)
                if 0 < dx < 50 and abs(dy) < config.lane_width * 0.8:
                    desired_gap = 10 + v['vx'] * 1.5
                    if dx < desired_gap:
                        v['ax'] -= (desired_gap - dx) * 0.5
        
        v['vx'] = max(0, v['vx'])
        v['yaw_rate'] = np.random.randn() * 0.02
        return v
    
    def _apply_anomaly(self, v: Dict, config: ScenarioConfig) -> Dict:
        """Apply anomalous behavior."""
        atype = v.get('anomaly_type', 'hard_braking')
        
        if atype == 'sudden_lane_change':
            v['ay'] = np.random.choice([-5, 5])
            v['ax'] = np.random.randn() * 1.0
        elif atype == 'hard_braking':
            v['ax'] = -8.0 + np.random.randn() * 1.0
            v['ay'] = np.random.randn() * 0.5
        elif atype == 'acceleration_spike':
            v['ax'] = 6.0 + np.random.randn() * 1.0
            v['ay'] = np.random.randn() * 0.3
        elif atype == 'zigzag':
            v['ay'] = 4.0 * np.sin(v.get('anomaly_duration', 0) * 0.5)
            v['ax'] = np.random.randn() * 0.5
        elif atype == 'erratic_steering':
            v['yaw_rate'] = np.random.randn() * 0.5
            v['ay'] = np.random.randn() * 3.0
            v['ax'] = np.random.randn() * 2.0
        
        return v
    
    def generate_all_scenarios(self) -> Dict[str, Dict]:
        """Generate all preset scenarios."""
        results = {}
        for name, config in self.SCENARIO_PRESETS.items():
            results[name] = self.generate_scenario(config)
        return results
    
    def save_scenario(self, scenario: Dict, filepath: str):
        """Save scenario to JSON."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        def convert(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            elif isinstance(obj, (np.floating,)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        with open(filepath, 'w') as f:
            json.dump(scenario, f, default=convert, indent=2)
