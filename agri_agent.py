"""
Agri Agent - Clean Implementation
A modern agricultural recommendation system using Google Gemini AI
"""
import os
import json
import re
from typing import Dict, Any, Optional
from dataclasses import dataclass
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

@dataclass
class CropAnalysis:
    """Data class for crop analysis results"""
    crop_name: str
    current_values: Dict[str, float]
    optimized_values: Dict[str, float]
    recommendations: str
    knowledge_base_info: Dict[str, str]

class AgriAgent:
    """Modern Agricultural Agent with Gemini AI"""
    
    def __init__(self):
        # Initialize Gemini AI
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        genai.configure(api_key=self.api_key)
        
        # Try different model names
        model_names = [
            "gemini-2.0-flash-exp",
            "gemini-1.5-flash",
            "gemini-1.5-flash-latest", 
            "gemini-pro"
        ]
        
        self.model = None
        for model_name in model_names:
            try:
                self.model = genai.GenerativeModel(model_name)
                print(f"✅ Successfully initialized {model_name}")
                break
            except Exception as e:
                print(f"❌ Failed to initialize {model_name}: {e}")
                continue
        
        if not self.model:
            raise RuntimeError("Failed to initialize any Gemini model")
        
        # Load knowledge base
        self.knowledge_base = self._load_knowledge_base()
        
        # Crop optimization parameters
        self.crop_ranges = {
            "rice": {
                "soil_ph": (5.5, 6.5),
                "soil_moisture": (80, 100),
                "n": (100, 120),
                "p": (40, 50),
                "k": (40, 50)
            },
            "wheat": {
                "soil_ph": (6.0, 7.0),
                "soil_moisture": (60, 70),
                "n": (100, 150),
                "p": (40, 60),
                "k": (30, 50)
            },
            "corn": {
                "soil_ph": (5.8, 7.0),
                "soil_moisture": (60, 70),
                "n": (125, 150),
                "p": (50, 60),
                "k": (30, 40)
            },
            "potato": {
                "soil_ph": (5.5, 6.0),
                "soil_moisture": (65, 80),
                "n": (100, 150),
                "p": (150, 200),
                "k": (150, 250)
            },
            "soybean": {
                "soil_ph": (6.0, 7.0),
                "soil_moisture": (50, 70),
                "n": (15, 25),
                "p": (40, 60),
                "k": (80, 100)
            },
            "cotton": {
                "soil_ph": (5.8, 8.0),
                "soil_moisture": (60, 75),
                "n": (100, 150),
                "p": (50, 70),
                "k": (80, 100)
            },
            "tomato": {
                "soil_ph": (6.0, 6.8),
                "soil_moisture": (65, 75),
                "n": (150, 200),
                "p": (80, 100),
                "k": (150, 200)
            },
            "sugarcane": {
                "soil_ph": (6.0, 6.5),
                "soil_moisture": (70, 80),
                "n": (150, 250),
                "p": (60, 80),
                "k": (100, 150)
            },
            "sunflower": {
                "soil_ph": (6.0, 6.8),
                "soil_moisture": (60, 70),
                "n": (60, 90),
                "p": (40, 60),
                "k": (40, 70)
            },
            "barley": {
                "soil_ph": (6.0, 8.5),
                "soil_moisture": (50, 70),
                "n": (45, 90),
                "p": (15, 30),
                "k": (15, 30)
            }
        }
        
        # Crop synonyms for better recognition
        self.crop_synonyms = {
            "paddy": "rice", "chawal": "rice", "dhaan": "rice",
            "maize": "corn", "makka": "corn",
            "aloo": "potato", "alu": "potato",
            "soya": "soybean", "soyabean": "soybean",
            "ganna": "sugarcane",
            "kapas": "cotton",
            "tamatar": "tomato",
            "surajmukhi": "sunflower",
            "jau": "barley", "gehu": "wheat"
        }
    
    def _load_knowledge_base(self) -> Dict[str, Any]:
        """Load crop knowledge base from JSON file"""
        try:
            kb_path = os.path.join(os.path.dirname(__file__), "KnowledgeBase.json")
            with open(kb_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not load knowledge base: {e}")
            return {}
    
    def _normalize_crop_name(self, crop: str) -> str:
        """Normalize crop name using synonyms"""
        crop = crop.lower().strip()
        return self.crop_synonyms.get(crop, crop)
    
    def _extract_crop_and_values(self, user_input: str) -> Dict[str, Any]:
        """Extract crop and soil values from user input using Gemini AI"""
        prompt = f"""
        Extract the crop name and soil parameters from this agricultural query:
        "{user_input}"
        
        Return a JSON object with this exact format:
        {{
            "crop": "crop_name",
            "soil_ph": number_or_null,
            "soil_moisture": number_or_null,
            "n": number_or_null,
            "p": number_or_null,
            "k": number_or_null
        }}
        
        Crop should be one of: rice, wheat, corn, potato, soybean, cotton, tomato, sugarcane, sunflower, barley
        Include synonyms: paddy=rice, maize=corn, aloo=potato, etc.
        Extract only numeric values, ignore units.
        Return only valid JSON, no other text.
        """
        
        try:
            response = self.model.generate_content(prompt)
            content = response.text.strip()
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            print(f"AI extraction failed: {e}")
        
        # Fallback: regex parsing
        return self._fallback_extraction(user_input)
    
    def _fallback_extraction(self, user_input: str) -> Dict[str, Any]:
        """Fallback extraction using regex"""
        text = user_input.lower()
        
        # Extract crop
        crop = "rice"  # default
        for crop_name in self.crop_ranges.keys():
            if crop_name in text:
                crop = crop_name
                break
        for synonym, actual in self.crop_synonyms.items():
            if synonym in text:
                crop = actual
                break
        
        # Extract numbers
        def find_number(pattern):
            match = re.search(pattern, text)
            return float(match.group(1)) if match else None
        
        return {
            "crop": crop,
            "soil_ph": find_number(r'ph\s*[:\-]?\s*([0-9.]+)'),
            "soil_moisture": find_number(r'moisture\s*[:\-]?\s*([0-9.]+)'),
            "n": find_number(r'\bn\s*[:\-]?\s*([0-9.]+)'),
            "p": find_number(r'\bp\s*[:\-]?\s*([0-9.]+)'),
            "k": find_number(r'\bk\s*[:\-]?\s*([0-9.]+)')
        }
    
    def _optimize_values(self, crop: str, current_values: Dict[str, float]) -> Dict[str, float]:
        """Optimize soil and nutrient values for the crop"""
        if crop not in self.crop_ranges:
            return current_values
        
        ranges = self.crop_ranges[crop]
        optimized = {}
        
        for param, (min_val, max_val) in ranges.items():
            current = current_values.get(param)
            if current is None:
                # If no current value, suggest optimal (midpoint)
                optimized[param] = round((min_val + max_val) / 2, 1)
            else:
                # Optimize towards range if outside, or slightly towards optimal
                if current < min_val:
                    optimized[param] = min_val
                elif current > max_val:
                    optimized[param] = max_val
                else:
                    # Move slightly towards optimal (midpoint)
                    optimal = (min_val + max_val) / 2
                    adjusted = current + (optimal - current) * 0.2
                    optimized[param] = round(max(min_val, min(max_val, adjusted)), 1)
        
        return optimized
    
    def _generate_recommendations(self, crop: str, current_values: Dict[str, float], 
                                optimized_values: Dict[str, float]) -> str:
        """Generate recommendations using Gemini AI"""
        kb_info = self.knowledge_base.get(crop, {})
        
        prompt = f"""
        Generate concise agricultural recommendations for {crop} cultivation:
        
        Current Values: {current_values}
        Optimized Targets: {optimized_values}
        
        Knowledge Base Info:
        - Fertilizer Tips: {kb_info.get('fertilizer_tips', 'N/A')}
        - Pest Control: {kb_info.get('pest_control', 'N/A')}
        - Cultivation Plan: {kb_info.get('plan', 'N/A')}
        
        Provide:
        1. Key optimization targets
        2. 3-4 actionable steps for fertilization and soil management
        3. Keep under 150 words
        4. Be practical and specific
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"AI recommendation failed: {e}")
            return self._fallback_recommendations(crop, current_values, optimized_values)
    
    def _fallback_recommendations(self, crop: str, current_values: Dict[str, float], 
                                optimized_values: Dict[str, float]) -> str:
        """Fallback recommendations without AI"""
        recommendations = [f"Crop: {crop.title()}"]
        
        # Add optimization targets
        targets = []
        for param, value in optimized_values.items():
            if param == 'soil_ph':
                targets.append(f"pH: {value}")
            elif param == 'soil_moisture':
                targets.append(f"Moisture: {value}%")
            else:
                targets.append(f"{param.upper()}: {value} kg/ha")
        
        recommendations.append("Targets: " + ", ".join(targets))
        
        # Add knowledge base info
        kb_info = self.knowledge_base.get(crop, {})
        if kb_info.get('fertilizer_tips'):
            recommendations.append(f"Fertilization: {kb_info['fertilizer_tips']}")
        if kb_info.get('pest_control'):
            recommendations.append(f"Pest Control: {kb_info['pest_control']}")
        
        return "\n\n".join(recommendations)
    
    def analyze_crop(self, user_input: str) -> CropAnalysis:
        """Main method to analyze crop requirements"""
        print(f"🌱 Analyzing: {user_input}")
        
        # Extract information
        extracted = self._extract_crop_and_values(user_input)
        crop = self._normalize_crop_name(extracted["crop"])
        
        # Current values
        current_values = {
            k: v for k, v in extracted.items() 
            if k != "crop" and v is not None
        }
        
        # Optimize values
        optimized_values = self._optimize_values(crop, current_values)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(crop, current_values, optimized_values)
        
        # Get knowledge base info
        kb_info = self.knowledge_base.get(crop, {})
        
        return CropAnalysis(
            crop_name=crop,
            current_values=current_values,
            optimized_values=optimized_values,
            recommendations=recommendations,
            knowledge_base_info={
                "fertilizer_tips": kb_info.get("fertilizer_tips", ""),
                "pest_control": kb_info.get("pest_control", ""),
                "plan": kb_info.get("plan", ""),
                "gov_schemes": kb_info.get("gov_schemes", ""),
                "equipment": kb_info.get("equipment", "")
            }
        )

# Convenience functions for Flask app compatibility
def run_agent_from_structured_inputs(crop: str, soil_type: str, soil_ph: Any, 
                                   soil_moisture: Any, n: Any, p: Any, k: Any) -> Dict[str, Any]:
    """Run analysis from structured inputs (Flask compatibility)"""
    try:
        agent = AgriAgent()
        
        # Create user input string
        user_input = f"Crop: {crop}, soil type: {soil_type}, soil pH: {soil_ph}, soil moisture: {soil_moisture}%, N: {n} kg/ha, P: {p} kg/ha, K: {k} kg/ha"
        
        # Analyze
        analysis = agent.analyze_crop(user_input)
        
        return {
            "crop_name": analysis.crop_name,
            "optimized_values": analysis.optimized_values,
            "remedies_text": analysis.recommendations
        }
    except Exception as e:
        print(f"Error in analysis: {e}")
        return {
            "crop_name": crop,
            "optimized_values": {},
            "remedies_text": f"Analysis failed: {e}"
        }

def run_agent_from_text(user_text: str) -> Dict[str, Any]:
    """Run analysis from text input (Flask compatibility)"""
    try:
        agent = AgriAgent()
        analysis = agent.analyze_crop(user_text)
        
        return {
            "crop_name": analysis.crop_name,
            "optimized_values": analysis.optimized_values,
            "remedies_text": analysis.recommendations
        }
    except Exception as e:
        print(f"Error in analysis: {e}")
        return {
            "crop_name": "unknown",
            "optimized_values": {},
            "remedies_text": f"Analysis failed: {e}"
        }

# Export knowledge base for Flask app
try:
    agent = AgriAgent()
    CROP_KNOWLEDGE_BASE = agent.knowledge_base
except:
    CROP_KNOWLEDGE_BASE = {}

if __name__ == "__main__":
    # Test the agent
    agent = AgriAgent()
    
    # Test with sample data
    test_input = "I'm growing rice in clay soil with pH 5.0, moisture 23%, N: 99 kg/ha, P: 65 kg/ha, K: 77 kg/ha"
    
    analysis = agent.analyze_crop(test_input)
    
    print("\n=== ANALYSIS RESULTS ===")
    print(f"Crop: {analysis.crop_name}")
    print(f"Current Values: {analysis.current_values}")
    print(f"Optimized Values: {analysis.optimized_values}")
    print(f"\nRecommendations:\n{analysis.recommendations}")
