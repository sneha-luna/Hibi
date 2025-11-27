import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import io

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 15px;
        font-size: 18px;
        border-radius: 10px;
        border: none;
        cursor: pointer;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.05);
    }
    .disease-card {
        background-color: white;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 20px 0;
    }
    .title {
        color: white;
        text-align: center;
        font-size: 3em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .subtitle {
        color: white;
        text-align: center;
        font-size: 1.5em;
        margin-bottom: 30px;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'landing'
if 'model' not in st.session_state:
    st.session_state.model = None

# Disease information
DISEASE_INFO = {
    'Chlorotic Ringspot Virus': {
        'description': 'A viral disease causing yellow ring patterns on leaves. This pathogen spreads through infected plant material and insect vectors, particularly thrips and aphids.',
        'symptoms': [
            'Circular yellow or chlorotic ring patterns on leaves',
            'Stunted plant growth and development',
            'Reduced fruit yield and quality',
            'Leaf distortion and curling',
            'Mosaic patterns on foliage'
        ],
        'causes': [
            'Transmission by insect vectors (thrips, aphids)',
            'Use of infected planting material',
            'Mechanical transmission through pruning tools',
            'Plant-to-plant contact'
        ],
        'treatment': [
            'Remove and destroy infected plants immediately',
            'Control insect vectors using appropriate insecticides',
            'Use certified disease-free planting material',
            'Implement strict sanitation practices',
            'Apply neem oil or insecticidal soap'
        ],
        'prevention': [
            'Plant resistant varieties when available',
            'Maintain proper plant spacing for air circulation',
            'Regular monitoring and early detection',
            'Control weed hosts around the field',
            'Disinfect pruning tools between plants'
        ],
        'severity': 'High',
        'spread_rate': 'Moderate to Fast'
    },
    'Fungal Root Rot': {
        'description': 'A serious fungal infection affecting the root system, caused by various soil-borne pathogens including Pythium, Phytophthora, and Rhizoctonia species.',
        'symptoms': [
            'Wilting despite adequate soil moisture',
            'Yellowing and dropping of lower leaves',
            'Dark, mushy, or blackened roots',
            'Stunted growth and poor vigor',
            'Plant collapse in severe cases',
            'Foul odor from root zone'
        ],
        'causes': [
            'Overwatering and poor drainage',
            'Contaminated soil or water',
            'Dense, compacted soil conditions',
            'High soil temperatures',
            'Previous infection in the same location'
        ],
        'treatment': [
            'Improve soil drainage immediately',
            'Reduce watering frequency',
            'Apply appropriate fungicides (copper-based or biological)',
            'Remove severely infected plants',
            'Treat soil with fungicidal drenches',
            'Consider soil solarization'
        ],
        'prevention': [
            'Ensure proper drainage in planting areas',
            'Avoid overwatering plants',
            'Use well-draining soil mixes',
            'Practice crop rotation',
            'Maintain proper soil pH (6.0-7.0)',
            'Use raised beds in poorly drained areas'
        ],
        'severity': 'Very High',
        'spread_rate': 'Moderate'
    },
    'Fungal_Infected': {
        'description': 'General fungal infection affecting above-ground plant parts, including leaves, stems, and fruits. Common types include leaf spot, powdery mildew, and anthracnose.',
        'symptoms': [
            'Spots or lesions on leaves (brown, black, or yellow)',
            'Powdery white or gray coating on surfaces',
            'Leaf discoloration and premature drop',
            'Stem lesions or cankers',
            'Fruit rot and blemishes',
            'Reduced photosynthesis capacity'
        ],
        'causes': [
            'High humidity and moisture on plant surfaces',
            'Poor air circulation',
            'Overhead watering practices',
            'Dense plant canopy',
            'Infected plant debris',
            'Favorable temperature conditions (60-80°F)'
        ],
        'treatment': [
            'Remove and dispose of infected plant parts',
            'Apply appropriate fungicides (copper, sulfur, or systemic)',
            'Improve air circulation around plants',
            'Reduce leaf wetness duration',
            'Use biological controls (Bacillus subtilis)',
            'Apply neem oil or potassium bicarbonate sprays'
        ],
        'prevention': [
            'Water at the base of plants, avoid wetting foliage',
            'Provide adequate spacing between plants',
            'Prune to improve air circulation',
            'Remove fallen leaves and plant debris',
            'Apply preventive fungicide sprays',
            'Choose resistant varieties when possible'
        ],
        'severity': 'Moderate to High',
        'spread_rate': 'Fast (especially in humid conditions)'
    },
    'Healthy': {
        'description': 'Plant is in optimal health with no visible signs of disease or stress. Shows vigorous growth and proper development.',
        'symptoms': [
            'Vibrant, uniform green color',
            'Strong, upright growth habit',
            'No spots, discoloration, or lesions',
            'Healthy root development',
            'Normal leaf size and shape',
            'Active new growth'
        ],
        'causes': [
            'Proper nutrition and fertilization',
            'Adequate water management',
            'Good soil health',
            'Optimal growing conditions',
            'Effective pest and disease management'
        ],
        'treatment': [
            'No treatment needed',
            'Continue regular care routine',
            'Monitor for early signs of problems',
            'Maintain optimal growing conditions'
        ],
        'prevention': [
            'Continue balanced fertilization program',
            'Maintain consistent watering schedule',
            'Regular monitoring and inspection',
            'Practice good sanitation',
            'Provide adequate light and temperature',
            'Implement integrated pest management'
        ],
        'severity': 'None',
        'spread_rate': 'N/A'
    }
}

def load_model(model_file):
    """Load the trained model"""
    try:
        model = tf.keras.models.load_model(model_file)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def preprocess_image(image):
    """Preprocess image for model prediction"""
    # Resize image to match model input (adjust size as per your model)
    img = image.resize((224, 224))
    # Convert to array
    img_array = np.array(img)
    # Normalize pixel values
    img_array = img_array / 255.0
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def is_valid_leaf_image(image):
    """Check if the uploaded image is likely a plant leaf"""
    try:
        # Convert image to numpy array
        img_array = np.array(image)
        
        # Check if image has 3 channels (RGB)
        if len(img_array.shape) != 3 or img_array.shape[2] != 3:
            return False
        
        # Convert to HSV for color analysis
        from PIL import ImageStat
        
        # Get color statistics
        stat = ImageStat.Stat(image)
        
        # Get RGB means
        r_mean, g_mean, b_mean = stat.mean
        
        # Check if image has predominantly green colors (typical for leaves)
        # Leaves should have higher green values
        green_dominant = g_mean > r_mean * 0.7 and g_mean > b_mean * 0.7
        
        # Check if image is not too dark or too bright
        brightness = sum(stat.mean) / 3
        acceptable_brightness = 20 < brightness < 240
        
        # Check if image has reasonable variation (not blank)
        std_dev = sum(stat.stddev) / 3
        has_variation = std_dev > 10
        
        return green_dominant and acceptable_brightness and has_variation
        
    except Exception as e:
        return False

def predict_disease(model, image):
    """Predict disease from image"""
    processed_img = preprocess_image(image)
    predictions = model.predict(processed_img)
    
    # Class names (adjust order based on your model)
    class_names = ['Chlorotic Ringspot Virus', 'Fungal Root Rot', 'Fungal_Infected', 'Healthy']
    
    predicted_class_idx = np.argmax(predictions[0])
    predicted_class = class_names[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx] * 100
    
    return predicted_class, confidence, predictions[0]

# Landing Page
def landing_page():
    st.markdown('<h1 class="title">🌱 Plant Disease Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered Disease Identification for Healthier Plants</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
            <div class="disease-card">
                <h2 style="text-align: center; color: #667eea;">Welcome!</h2>
                <p style="text-align: center; font-size: 18px; color: #555;">
                    Upload an image of your plant and our AI will detect potential diseases instantly.
                </p>
                <ul style="font-size: 16px; color: #666;">
                    <li>🔍 Accurate disease detection</li>
                    <li>⚡ Instant results</li>
                    <li>💡 Treatment recommendations</li>
                    <li>🌿 Supports multiple disease types</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("Get Started →", key="get_started"):
            st.session_state.page = 'home'
            st.rerun()

# Home Page
def home_page():
    st.markdown('<h1 class="title">🌱 Plant Disease Detector</h1>', unsafe_allow_html=True)
    
    # Back button
    if st.button("← Back to Landing Page"):
        st.session_state.page = 'landing'
        st.rerun()
    
    st.markdown("---")
    
    # Model loading section
    st.markdown('<div class="disease-card">', unsafe_allow_html=True)
    st.subheader("📦 Step 1: Load Model")
    
    # Try to load the model automatically
    if st.session_state.model is None:
        try:
            with st.spinner("Loading model..."):
                st.session_state.model = tf.keras.models.load_model('plant_disease_model.h5')
                st.success("✅ Model 'plant_disease_model.h5' loaded successfully!")
        except Exception as e:
            st.error(f"❌ Could not load 'plant_disease_model.h5': {str(e)}")
            st.info("Please ensure 'plant_disease_model.h5' is in the same directory as this script.")
            
            # Fallback: Allow manual upload
            st.markdown("**Or upload your model manually:**")
            model_file = st.file_uploader(
                "Upload your trained model (.h5 or .keras format)",
                type=['h5', 'keras'],
                help="Upload the pre-trained model file"
            )
            
            if model_file is not None:
                with st.spinner("Loading uploaded model..."):
                    st.session_state.model = load_model(model_file)
                    if st.session_state.model:
                        st.success("✅ Model loaded successfully!")
    else:
        st.success("✅ Model is ready!")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Image upload section
    if st.session_state.model is not None:
        st.markdown('<div class="disease-card">', unsafe_allow_html=True)
        st.subheader("📸 Step 2: Upload Plant Image")
        
        uploaded_image = st.file_uploader(
            "Choose an image of your plant",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of the plant leaf or affected area"
        )
        
        if uploaded_image is not None:
            # Display uploaded image
            col1, col2 = st.columns(2)
            
            with col1:
                image = Image.open(uploaded_image)
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            with col2:
                # Validate if image is a leaf
                with st.spinner("Validating image..."):
                    if not is_valid_leaf_image(image):
                        st.error("⚠️ **Invalid Image Detected!**")
                        st.warning("""
                        This image does not appear to be a **hibiscus leaf**. 
                        
                        Please upload:
                        - Clear image of a **hibiscus plant leaf**
                        - Image with good lighting
                        - Close-up view of the leaf
                        - Avoid blurry or dark images
                        """)
                    else:
                        with st.spinner("Analyzing image..."):
                            # Make prediction
                            disease, confidence, all_predictions = predict_disease(st.session_state.model, image)
                            
                            # Display results
                            st.markdown(f"### 🔬 Diagnosis Result")
                            
                            if disease == 'Healthy':
                                st.success(f"**{disease}** ✅")
                            else:
                                st.warning(f"**{disease}** ⚠️")
                            
                            st.metric("Confidence", f"{confidence:.2f}%")
                            
                            # Show all predictions
                            with st.expander("View All Predictions"):
                                class_names = ['Chlorotic Ringspot Virus', 'Fungal Root Rot', 'Fungal_Infected', 'Healthy']
                                for i, class_name in enumerate(class_names):
                                    st.write(f"{class_name}: {all_predictions[i]*100:.2f}%")
            
            # Only show disease information if image is valid
            if is_valid_leaf_image(image):
                # Disease information
                st.markdown("---")
                st.markdown(f"### 📋 Detailed Information About {disease}")
                
                info = DISEASE_INFO[disease]
                
                # Severity and Spread Rate
                col1, col2 = st.columns(2)
                with col1:
                    if info['severity'] == 'Very High':
                        st.error(f"🚨 **Severity:** {info['severity']}")
                    elif info['severity'] == 'High':
                        st.warning(f"⚠️ **Severity:** {info['severity']}")
                    elif info['severity'] == 'Moderate to High':
                        st.warning(f"⚠️ **Severity:** {info['severity']}")
                    else:
                        st.success(f"✅ **Severity:** {info['severity']}")
                
                with col2:
                    st.info(f"📊 **Spread Rate:** {info['spread_rate']}")
                
                # Description
                st.markdown("#### 📖 Description")
                st.write(info['description'])
                
                # Symptoms
                st.markdown("#### 🔍 Symptoms")
                for symptom in info['symptoms']:
                    st.write(f"• {symptom}")
                
                # Causes
                st.markdown("#### 🦠 Causes")
                for cause in info['causes']:
                    st.write(f"• {cause}")
                
                # Treatment
                st.markdown("#### 💊 Treatment Methods")
                for treatment in info['treatment']:
                    st.write(f"• {treatment}")
                
                # Prevention
                st.markdown("#### 🛡️ Prevention Measures")
                for prevention in info['prevention']:
                    st.write(f"• {prevention}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("👆 Please upload your trained model first to start detection")

# Main app logic
if st.session_state.page == 'landing':
    landing_page()
else:
    home_page()