''' 
    VisionCaption AI

    @author 
    Designed & Developed by Mr. Vatsalya Verma 
    AI/ML Engineer, Cybersecurity Analyst & Full-Stack Developer
    
'''

import time
import io
import torch
import numpy as np
from PIL import Image
import gradio as gr
from transformers import AutoProcessor, BlipForConditionalGeneration
import os
import requests

# --- Model Manager ---
MODELS_CACHE = {}

def get_model(model_name: str):
    """Loads and caches HuggingFace BLIP models for fast inference."""
    if model_name not in MODELS_CACHE:
        print(f"Loading {model_name} into memory...")
        processor = AutoProcessor.from_pretrained(model_name)
        model = BlipForConditionalGeneration.from_pretrained(model_name)
        model.eval()
        MODELS_CACHE[model_name] = (processor, model)
    return MODELS_CACHE[model_name]

# Pre-load BLIP Large on app startup for instant readiness
try:
    get_model("Salesforce/blip-image-captioning-large")
except Exception as e:
    print(f"Pre-load warning: {e}")

# --- Helper Utilities ---
def preprocess_image(image: Image.Image, max_dim=768) -> Image.Image:
    """Resize image maintaining aspect ratio to accelerate CPU processing."""
    w, h = image.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_w, new_h = int(w * scale), int(h * scale)
        return image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return image

def extract_image_meta(image: Image.Image) -> str:
    """Extract metadata and dominant color palette from PIL Image."""
    w, h = image.size
    aspect_ratio = f"{w}:{h}"
    mode = image.mode
    
    # Calculate dominant color hexes
    img_small = image.copy()
    img_small.thumbnail((100, 100))
    paletted = img_small.convert('P', palette=Image.Palette.ADAPTIVE, colors=5)
    palette = paletted.getpalette()
    color_counts = sorted(paletted.getcolors(), reverse=True)
    
    hex_colors = []
    for count, index in color_counts[:5]:
        r = palette[index * 3]
        g = palette[index * 3 + 1]
        b = palette[index * 3 + 2]
        hex_colors.append(f"#{r:02x}{g:02x}{b:02x}")
        
    color_html = "".join([
        f'<span style="display:inline-block;width:24px;height:24px;background-color:{c};border-radius:50%;margin-right:8px;border:1px solid rgba(255,255,255,0.2);" title="{c}"></span>' 
        for c in hex_colors
    ])
    
    meta_html = f"""
    <div style="font-family: system-ui, sans-serif; line-height: 1.8; color: #cbd5e1;">
        <p style="margin:4px 0;"><strong>📐 Dimensions:</strong> {w} × {h} px</p>
        <p style="margin:4px 0;"><strong>📊 Aspect Ratio:</strong> {aspect_ratio}</p>
        <p style="margin:4px 0;"><strong>🎨 Color Mode:</strong> {mode}</p>
        <p style="margin:4px 0;"><strong>🎨 Dominant Palette:</strong></p>
        <div style="margin-top:6px;">{color_html}</div>
    </div>
    """
    return meta_html

def fetch_image_from_url(url: str) -> Image.Image:
    """Fetch image from a web URL safely."""
    if not url or not isinstance(url, str) or not url.strip():
        return None
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36'
    }
    response = requests.get(url.strip(), headers=headers, stream=True, timeout=12)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert('RGB')

# --- Core Inference Engine ---
def generate_caption_pipeline(input_image, image_url, model_choice, style, max_tokens, num_beams):
    raw_img = None
    
    # Priority 1: Check URL input if provided
    if image_url and isinstance(image_url, str) and image_url.strip():
        try:
            raw_img = fetch_image_from_url(image_url)
        except Exception as err:
            return (
                f"❌ Could not load image from URL: {str(err)}", 
                "Please verify the URL link and try again.", 
                'alt=""', 
                "⚠️ Invalid URL", 
                "<p style='color: #f87171;'>Failed to load image from URL.</p>"
            )
            
    # Priority 2: Use uploaded/selected file image if no URL used
    if raw_img is None and input_image is not None:
        if isinstance(input_image, np.ndarray):
            raw_img = Image.fromarray(input_image).convert('RGB')
        elif isinstance(input_image, Image.Image):
            raw_img = input_image.convert('RGB')
        else:
            raw_img = Image.open(input_image).convert('RGB')

    if raw_img is None:
        return (
            "⚠️ Please upload an image or paste a valid Image URL first.", 
            "Upload an image or URL to generate a social media post.", 
            'alt=""', 
            "⚡ Ready", 
            "<p style='color: #94a3b8;'>No image loaded.</p>"
        )

    start_time = time.time()
    proc_img = preprocess_image(raw_img, max_dim=768)
    
    model_id = "Salesforce/blip-image-captioning-large" if "large" in model_choice.lower() else "Salesforce/blip-image-captioning-base"
    processor, model = get_model(model_id)
    
    # Prompt engineering based on selected output style
    prompt_text = ""
    if "Social Media" in style:
        prompt_text = "a photo of"
    elif "Accessibility" in style:
        prompt_text = "an image showing"
    elif "Detailed" in style:
        prompt_text = "a detailed description of"
        
    if prompt_text:
        inputs = processor(images=proc_img, text=prompt_text, return_tensors="pt")
    else:
        inputs = processor(images=proc_img, return_tensors="pt")

    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_length=int(max_tokens), 
            num_beams=int(num_beams),
            min_length=15,
            repetition_penalty=1.2
        )

    raw_caption = processor.decode(out[0], skip_special_tokens=True).strip()
    
    elapsed = time.time() - start_time
    time_badge = f"⚡ Generated in {elapsed:.2f} seconds"
    
    # Formatting caption
    if raw_caption:
        caption_formatted = raw_caption[0].upper() + raw_caption[1:]
        if not caption_formatted.endswith('.'):
            caption_formatted += '.'
    else:
        caption_formatted = "No caption generated."
        
    # Generating Social Media Post with formatted hashtags
    words = [w.strip(".,!?").lower() for w in caption_formatted.split() if len(w) > 3]
    unique_words = list(dict.fromkeys(words))
    stop_words = {'photo', 'image', 'showing', 'picture', 'with', 'that', 'from', 'this', 'there', 'some'}
    filtered_words = [w for w in unique_words if w not in stop_words][:6]
    
    hashtags = " ".join([f"#{w}" for w in filtered_words])
    if not hashtags:
        hashtags = "#AI #VisionAI #ComputerVision #Tech"
    else:
        hashtags += " #AI #VisionAI #Tech #Innovation"

    social_post = f"""📸 Visual Insight

{caption_formatted}

✨ Generated with Deep Learning & Vision-Language Transformers.

{hashtags}"""

    alt_text = f'alt="{caption_formatted.replace(chr(34), "")}"'
    image_meta = extract_image_meta(raw_img)
    
    return caption_formatted, social_post, alt_text, time_badge, image_meta

# --- Custom CSS Styling with Sticky Top Navbar & Responsive Mobile Layout ---
CUSTOM_CSS = """
/* Deep Space Background with Twinkling Star Field */
body, .gradio-container {
    background-color: #030712 !important;
    background-image: 
        radial-gradient(2px 2px at 20px 30px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 40px 70px, #e2e8f0, rgba(0,0,0,0)),
        radial-gradient(1px 1px at 90px 40px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 160px 120px, #c084fc, rgba(0,0,0,0)),
        radial-gradient(1.5px 1.5px at 230px 190px, #818cf8, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 300px 60px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(1px 1px at 370px 240px, #94a3b8, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 450px 150px, #38bdf8, rgba(0,0,0,0)),
        radial-gradient(1.5px 1.5px at 520px 310px, #ffffff, rgba(0,0,0,0));
    background-repeat: repeat;
    background-size: 500px 500px;
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif !important;
    color: #f1f5f9 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* Sticky Top Glassmorphism Navbar */
.sticky-navbar {
    position: sticky;
    top: 0;
    left: 0;
    right: 0;
    z-index: 9999;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.85rem 1.8rem;
    background: rgba(3, 7, 18, 0.85);
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    box-shadow: 0 4px 25px rgba(0, 0, 0, 0.6);
    margin-bottom: 1.5rem;
    border-radius: 0 0 16px 16px;
}

.nav-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 1.3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.nav-badge {
    background: rgba(99, 102, 241, 0.2);
    border: 1px solid rgba(99, 102, 241, 0.4);
    color: #a5b4fc;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}

.nav-links {
    display: flex;
    align-items: center;
    gap: 12px;
}

.nav-link-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    color: #cbd5e1;
    text-decoration: none;
    font-size: 0.88rem;
    font-weight: 600;
    padding: 0.45rem 1rem;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    transition: all 0.25s ease;
    white-space: nowrap;
}

.nav-link-btn:hover {
    color: #ffffff;
    background: rgba(168, 85, 247, 0.3);
    border-color: rgba(168, 85, 247, 0.6);
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(168, 85, 247, 0.3);
}

/* Header Banner */
.main-header {
    text-align: center;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(168, 85, 247, 0.15), rgba(236, 72, 153, 0.12));
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 20px;
    padding: 2rem 1.2rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(16px);
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
}

.main-header h1 {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
    letter-spacing: -0.02em;
}

.main-header p {
    color: #cbd5e1;
    font-size: 1.08rem;
    max-width: 680px;
    margin: 8px auto;
}

.main-header .author-tag {
    font-size: 1.05rem;
    font-weight: 700;
    margin-top: 10px;
    background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Cosmic Panel Cards */
.panel-card {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 35px 0 rgba(0, 0, 0, 0.5) !important;
    backdrop-filter: blur(16px) !important;
    padding: 1.25rem !important;
}

/* Glowing Primary Button */
.generate-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #ec4899) !important;
    color: white !important;
    font-size: 1.08rem !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 0.85rem 1.5rem !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.45) !important;
}

.generate-btn:hover {
    transform: translateY(-2px) scale(1.01) !important;
    box-shadow: 0 8px 28px rgba(168, 85, 247, 0.65) !important;
}

/* Star Shower Animation Canvas */
.star-shower {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}

.shooting-star {
    position: absolute;
    top: -100px;
    width: 150px;
    height: 2px;
    background: linear-gradient(90deg, rgba(255,255,255,1), rgba(192,132,252,0.8), transparent);
    box-shadow: 0 0 12px rgba(192,132,252,0.8);
    border-radius: 50%;
    animation: meteorShower 5s infinite linear;
}

.shooting-star:nth-child(1) { left: 20%; animation-delay: 0s; animation-duration: 4s; }
.shooting-star:nth-child(2) { left: 50%; animation-delay: 1.8s; animation-duration: 4.8s; }
.shooting-star:nth-child(3) { left: 75%; animation-delay: 3.2s; animation-duration: 3.6s; }
.shooting-star:nth-child(4) { left: 90%; animation-delay: 0.9s; animation-duration: 5.2s; }

@keyframes meteorShower {
    0% {
        transform: translateY(0) translateX(0) rotate(-40deg);
        opacity: 1;
    }
    60% {
        opacity: 0.9;
    }
    100% {
        transform: translateY(1200px) translateX(-1200px) rotate(-40deg);
        opacity: 0;
    }
}

.time-badge-box {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 0.5rem;
}

/* Custom Cosmic Footer */
.custom-footer {
    margin-top: 2.5rem;
    padding: 2rem 1.5rem;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 20px;
    backdrop-filter: blur(16px);
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.6);
    text-align: center;
    position: relative;
    z-index: 10;
}

.footer-content {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    max-width: 1100px;
    margin: 0 auto 1.2rem auto;
}

.footer-brand {
    text-align: left;
}

.footer-brand h3 {
    font-size: 1.25rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}

.footer-brand p {
    color: #94a3b8;
    font-size: 0.88rem;
    margin: 0;
}

.social-links {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}

.social-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0.6rem 1.2rem;
    border-radius: 12px;
    font-size: 0.9rem;
    font-weight: 600;
    color: #ffffff;
    text-decoration: none;
    transition: all 0.3s ease;
    border: 1px solid rgba(255, 255, 255, 0.12);
}

.social-btn.linkedin {
    background: linear-gradient(135deg, #0a66c2, #0077b5);
    box-shadow: 0 4px 15px rgba(10, 102, 194, 0.35);
}

.social-btn.linkedin:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 22px rgba(10, 102, 194, 0.6);
}

.social-btn.github {
    background: linear-gradient(135deg, #24292e, #1b1f23);
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.4);
}

.social-btn.github:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 22px rgba(255, 255, 255, 0.25);
    border-color: rgba(255, 255, 255, 0.3);
}

.footer-bottom {
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    padding-top: 1rem;
    color: #64748b;
    font-size: 0.85rem;
}

.footer-bottom strong {
    color: #cbd5e1;
}

/* Hide default Gradio branding footer */
footer:not(.custom-footer) {
    display: none !important;
}

/* Mobile & Tablet Responsiveness */
@media (max-width: 768px) {
    .sticky-navbar {
        flex-direction: column;
        gap: 12px;
        padding: 0.8rem 1rem;
        border-radius: 0 0 12px 12px;
    }
    
    .nav-brand {
        font-size: 1.15rem;
        flex-wrap: wrap;
        justify-content: center;
    }

    .nav-links {
        width: 100%;
        justify-content: center;
        gap: 8px;
    }

    .nav-link-btn {
        font-size: 0.82rem;
        padding: 0.35rem 0.75rem;
    }

    .main-header {
        padding: 1.4rem 1rem !important;
        margin-bottom: 1rem !important;
    }

    .main-header h1 {
        font-size: 1.8rem !important;
    }

    .main-header p {
        font-size: 0.95rem !important;
    }

    .footer-content {
        flex-direction: column;
        text-align: center;
        gap: 1rem;
    }

    .footer-brand {
        text-align: center;
    }

    .social-links {
        justify-content: center;
    }
}
"""

# --- Gradio UI Layout ---
with gr.Blocks(title="VisionCaption AI") as demo:
    
    # Animated Star Shower Backdrop HTML
    gr.HTML("""
        <div class="star-shower">
            <div class="shooting-star"></div>
            <div class="shooting-star"></div>
            <div class="shooting-star"></div>
            <div class="shooting-star"></div>
        </div>
    """)
    
    # Sticky Top Navigation Bar
    gr.HTML("""
        <header class="sticky-navbar">
            <div class="nav-brand">
                <span>✨ VisionCaption AI</span>
                <span class="nav-badge">v2.0 • BLIP Vision AI</span>
            </div>
            <div class="nav-links">
                <a href="https://linkedin.com/in/vatsalya-verma" target="_blank" class="nav-link-btn">
                    <span>💼 LinkedIn</span>
                </a>
                <a href="https://github.com/vatsalyaverma04" target="_blank" class="nav-link-btn">
                    <span>💻 GitHub</span>
                </a>
            </div>
        </header>
    """)
    
    # Main Header Banner
    with gr.Column(elem_classes=["main-header"]):
        gr.HTML("""
            <h1>✨ VisionCaption AI ✨</h1>
            <p>Generate detailed image descriptions, social media posts, and accessibility ALT text using Vision-Language Transformers.</p>
            <div class="author-tag">— Created by Mr. Vatsalya Verma</div>
        """)
        
    with gr.Row(equal_height=False):
        
        # Left Column: Upload & Controls
        with gr.Column(scale=5, elem_classes=["panel-card"]):
            gr.Markdown("### 📤 Select or Load Image")
            
            with gr.Tabs():
                with gr.TabItem("🖼️ Upload File / Drag & Drop"):
                    input_img = gr.Image(type="pil", label="Upload Image", sources=["upload", "clipboard"])
                    
                with gr.TabItem("🔗 Image Web URL"):
                    image_url_input = gr.Textbox(
                        label="Paste Image Direct Link (URL)",
                        placeholder="https://images.unsplash.com/photo-example.jpg",
                        info="Paste an image URL from Unsplash, Pexels, or any website."
                    )

            # Preset Samples Gallery
            sample_dir = os.path.join(os.path.dirname(__file__), "samples")
            sample_files = []
            if os.path.exists(sample_dir):
                sample_files = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            if sample_files:
                gr.Examples(
                    examples=sample_files,
                    inputs=input_img,
                    label="💡 Click a Sample to Try Immediately"
                )

            gr.Markdown("### ⚙️ Generation Settings")
            model_choice = gr.Dropdown(
                choices=["BLIP Large (High Accuracy & Rich Detail)", "BLIP Base (Fast Mode)"],
                value="BLIP Large (High Accuracy & Rich Detail)",
                label="Vision Model",
                interactive=True
            )
            
            style_choice = gr.Radio(
                choices=["Detailed Scene Description", "Standard Summary", "Social Media / LinkedIn", "Web Accessibility ALT"],
                value="Detailed Scene Description",
                label="Caption Style",
                interactive=True
            )
            
            with gr.Accordion("🛠️ Advanced Model Hyperparameters", open=False):
                max_tokens = gr.Slider(minimum=20, maximum=150, value=80, step=5, label="Max Generated Tokens")
                num_beams = gr.Slider(minimum=1, maximum=5, value=3, step=1, label="Beam Search Width (Quality)")

            btn_generate = gr.Button("🚀 Generate AI Caption", elem_classes=["generate-btn"])

        # Right Column: Output Results
        with gr.Column(scale=7, elem_classes=["panel-card"]):
            
            with gr.Row(elem_classes=["time-badge-box"]):
                badge_output = gr.Markdown("⚡ Ready")

            gr.Markdown("### 🎯 Generated Output")
            
            with gr.Tabs():
                with gr.TabItem("📝 Detailed Description"):
                    caption_output = gr.Textbox(
                        label="AI Image Description", 
                        lines=3, 
                        buttons=["copy"],
                        placeholder="Generated caption will appear here..."
                    )
                    
                with gr.TabItem("📱 LinkedIn / Social Media Post"):
                    social_output = gr.Textbox(
                        label="Ready-to-Post LinkedIn Caption & Hashtags", 
                        lines=7, 
                        buttons=["copy"],
                        placeholder="Formatted social media post will appear here..."
                    )
                    
                with gr.TabItem("♿ Accessibility ALT Text"):
                    alt_output = gr.Textbox(
                        label="HTML Alt Attribute", 
                        lines=2, 
                        buttons=["copy"],
                        placeholder='alt="..."'
                    )
                    
                with gr.TabItem("📊 Image Metadata"):
                    meta_output = gr.HTML("<p style='color: #94a3b8;'>Upload an image or paste a URL to analyze properties.</p>")

    # Event Handlers
    btn_generate.click(
        fn=generate_caption_pipeline,
        inputs=[input_img, image_url_input, model_choice, style_choice, max_tokens, num_beams],
        outputs=[caption_output, social_output, alt_output, badge_output, meta_output]
    )

    # Custom Cosmic Footer HTML
    gr.HTML("""
        <footer class="custom-footer">
            <div class="footer-content">
                <div class="footer-brand">
                    <h3>✨ VisionCaption AI</h3>
                    <p>Multimodal Vision-Language Transformer Application</p>
                </div>
                <div class="social-links">
                    <a href="https://linkedin.com/in/vatsalya-verma" target="_blank" class="social-btn linkedin">
                        <svg width="18" height="18" fill="currentColor" viewBox="0 0 24 24"><path d="M19 3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14m-.5 15.5v-5.3a3.26 3.26 0 0 0-3.26-3.26c-.85 0-1.84.52-2.28 1.3v-1.11h-2.79v8.37h2.79v-4.93c0-.77.62-1.4 1.39-1.4a1.4 1.4 0 0 1 1.4 1.4v4.93h2.75M6.46 10.9v8.37H9.25V10.9H6.46M7.86 6.78a1.62 1.62 0 1 0 0 3.24 1.62 1.62 0 0 0 0-3.24z"/></svg>
                        <span>Connect on LinkedIn</span>
                    </a>
                    <a href="https://github.com/vatsalyaverma04" target="_blank" class="social-btn github">
                        <svg width="18" height="18" fill="currentColor" viewBox="0 0 24 24"><path d="M12 2A10 10 0 0 0 2 12c0 4.42 2.87 8.17 6.84 9.5.5.08.66-.23.66-.5v-1.69c-2.77.6-3.36-1.34-3.36-1.34-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.87 1.52 2.34 1.07 2.91.83.1-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.92 0-1.11.38-2 1.03-2.71-.1-.25-.45-1.29.1-2.64 0 0 .84-.27 2.75 1.02.79-.22 1.65-.33 2.5-.33.85 0 1.71.11 2.5.33 1.91-1.29 2.75-1.02 2.75-1.02.55 1.35.2 2.39.1 2.64.65.71 1.03 1.6 1.03 2.71 0 3.82-2.34 4.66-4.57 4.91.36.31.69.92.69 1.85V21c0 .27.16.59.67.5C19.14 20.16 22 16.42 22 12A10 10 0 0 0 12 2z"/></svg>
                        <span>View GitHub Repo</span>
                    </a>
                </div>
            </div>
            <div class="footer-bottom">
                <p>© 2026 <strong>VisionCaption AI</strong> • Designed & Developed by <strong>Mr. Vatsalya Verma</strong></p>
            </div>
        </footer>
    """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CUSTOM_CSS, share=False)
