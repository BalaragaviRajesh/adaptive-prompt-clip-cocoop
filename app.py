import os
import sqlite3
import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, render_template_string, send_from_directory, redirect, url_for, session
from werkzeug.security import generate_password_hash, check_password_hash
from pyngrok import ngrok
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import uuid
from datetime import datetime
import random

# ======================================================
# 1️⃣ Basic Setup
# ======================================================
APP_DIR = os.path.abspath(os.getcwd())
UPLOAD_FOLDER = os.path.join(APP_DIR, "static", "uploads")
HEATMAP_FOLDER = os.path.join(APP_DIR, "static", "heatmaps")
LOG_FOLDER = os.path.join(APP_DIR, "logs")
DB_PATH = os.path.join(APP_DIR, "users.db")
MODEL_PATH = os.path.join(APP_DIR, "model.pth")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(HEATMAP_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

# ======================================================
# 2️⃣ Flask App
# ======================================================
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "replace_this_in_prod")

# ======================================================
# 3️⃣ Database Setup
# ======================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE,
                password TEXT)""")
    conn.commit()
    conn.close()
init_db()

# ======================================================
# 4️⃣ Model Setup
# ======================================================
CLASSES = [
    "AnnualCrop","Forest","HerbaceousVegetation","Highway","Industrial",
    "Pasture","PermanentCrop","Residential","River","SeaLake"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ======================================================
# 5️⃣ Prediction Function with Dynamic Explanation
# ======================================================
def predict_image(img_path):
    image = Image.open(img_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    if confidence.item() < 0.6:
        return None, None, None, "❌ Not a valid satellite image."

    class_name = CLASSES[predicted.item()]
    adaptive_prompt = f"A satellite image of {class_name.lower()} region."

    dynamic_explanations = {
        "AnnualCrop": [
            "Seasonal crop fields showing planting cycles and soil texture patterns.",
            "Cultivated land used for rotating agricultural crops every growing season.",
            "Agricultural area monitored for crop yield and vegetation health levels."
        ],
        "Forest": [
            "Dense tree canopy with strong green reflectance and biodiversity richness.",
            "Thick vegetation region indicating carbon absorption and habitat stability.",
            "Tree-covered land vital for climate regulation and ecosystem diversity."
        ],
        "HerbaceousVegetation": [
            "Grassland area dominated by non-woody plants and open terrain.",
            "Smooth grassy region suitable for grazing and land cover studies.",
            "Mixed herb vegetation supporting ecological balance and soil protection zones."
        ],
        "Highway": [
            "Linear grey patterns showing roads connecting urban and rural zones.",
            "Visible transportation routes useful for traffic flow and mapping studies.",
            "Man-made asphalt surfaces crossing agricultural and residential landscapes widely."
        ],
        "Industrial": [
            "Large roof structures representing factories, warehouses, and dense constructions.",
            "Built-up industrial area with machinery, rooftops, and metallic reflections.",
            "Zone of economic activity with manufacturing units and high reflectance."
        ],
        "Pasture": [
            "Open green fields used for livestock grazing and rural development.",
            "Uniform grassy cover ideal for cattle feeding and soil conservation.",
            "Moderate vegetation density supporting animal husbandry and agricultural economy."
        ],
        "PermanentCrop": [
            "Grid-like plantations such as orchards or vineyards visible here.",
            "Perennial crop fields maintained throughout seasons for consistent yield analysis.",
            "Organized farming region showing uniform planting and irrigation patterns."
        ],
        "Residential": [
            "Clustered housing structures forming urban settlement and community networks.",
            "High-density buildings with roads indicating human habitation and infrastructure.",
            "Urban area characterized by rooftops, streets, and regular land use."
        ],
        "River": [
            "Curved reflective blue line representing flowing water body and banks.",
            "River channel supporting irrigation, ecosystems, and hydrological observations globally.",
            "Moving water surface separating land patches and feeding agricultural plains."
        ],
        "SeaLake": [
            "Large continuous blue area representing sea or inland lake.",
            "Water body reflecting sunlight used for climate and weather study.",
            "Extensive aquatic surface important for marine ecosystems and evaporation cycles."
        ]
    }

    explanation = random.choice(dynamic_explanations[class_name])

    plt.figure(figsize=(8, 3))
    plt.bar(CLASSES, probs.cpu().numpy()[0])
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Confidence Score")
    plt.title("Class Confidence")
    chart_path = os.path.join(HEATMAP_FOLDER, f"{uuid.uuid4()}.png")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()

    log_path = os.path.join(LOG_FOLDER, "predictions_log.txt")
    with open(log_path, "a") as f:
        f.write(f"{datetime.now()} | {class_name} | {confidence.item():.2f} | {os.path.basename(img_path)}\n")

    return class_name, adaptive_prompt, explanation, chart_path

# ======================================================
# 6️⃣ HTML Templates
# ======================================================
welcome_html = """
<h2>🌍 Welcome to EuroSAT Predictor</h2>
<a href="/login">Login</a> | <a href="/register">Register</a>
"""

login_html = """
<h2>🔐 Login</h2>
<form method="post">
  Username: <input type="text" name="username" required><br>
  Password: <input type="password" name="password" required><br>
  <button type="submit">Login</button>
</form>
<p>New user? <a href="/register">Register</a></p>
"""

register_html = """
<h2>📝 Register</h2>
<form method="post">
  Username: <input type="text" name="username" required><br>
  Password: <input type="password" name="password" required><br>
  <button type="submit">Register</button>
</form>
<p>Already have an account? <a href="/login">Login</a></p>
"""

predict_html = """
<h2>📷 Upload Satellite Image</h2>
<form action="/predict" method="post" enctype="multipart/form-data">
  <input type="file" name="file" required>
  <button type="submit">Upload & Predict</button>
</form>
<br><a href="/logout">Logout</a>
"""

result_html = """
<h2>✅ Prediction Result</h2>
<p><b>Device Used:</b> {{ device }}</p>
<img src="/uploads/{{ filename }}" width="250"><br><br>
<img src="/heatmaps/{{ chart_name }}" width="500"><br><br>
<p><b>Predicted Class:</b> {{ label }}</p>
<p><b>Adaptive Prompt:</b> {{ prompt }}</p>
<p><b>Explanation:</b> {{ explanation }}</p>
<p><a href="/download/{{ pdf_name }}">📄 Download PDF Report</a></p>
<h3>🧾 Recent Predictions</h3>
<pre>{{ logs }}</pre>
<a href="/predict">Predict Another</a> | <a href="/logout">Logout</a>
"""

# ======================================================
# 7️⃣ Routes
# ======================================================
@app.route("/")
def welcome():
    return render_template_string(welcome_html)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=?", (username,))
        user = c.fetchone()
        conn.close()
        if user and check_password_hash(user[2], password):
            session["user"] = username
            return redirect(url_for("predict"))
        else:
            return "❌ Invalid credentials. Try again."
    return render_template_string(login_html)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = generate_password_hash(request.form["password"])
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            return redirect(url_for("login"))
        except:
            return "⚠ Username already exists!"
    return render_template_string(register_html)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect(url_for("login"))
    if request.method == "POST":
        file = request.files["file"]
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        label, prompt, explanation, chart_path = predict_image(filepath)
        if label is None:
            return f"<h2>{explanation}</h2><a href='/predict'>Try Again</a>"

        pdf_name = f"{uuid.uuid4()}.pdf"
        pdf_path = os.path.join(LOG_FOLDER, pdf_name)
        c = canvas.Canvas(pdf_path, pagesize=letter)
        c.drawString(100, 750, f"Prediction Report - EuroSAT")
        c.drawString(100, 720, f"User: {session['user']}")
        c.drawString(100, 690, f"Predicted Class: {label}")
        c.drawString(100, 660, f"Prompt: {prompt}")
        c.drawString(100, 630, f"Explanation: {explanation}")
        c.drawString(100, 600, f"Generated: {datetime.now()}")
        c.save()

        log_path = os.path.join(LOG_FOLDER, "predictions_log.txt")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                lines = f.readlines()[-5:]
                logs = "".join(lines)
        else:
            logs = "No previous predictions."

        return render_template_string(
            result_html,
            filename=file.filename,
            label=label,
            prompt=prompt,
            explanation=explanation,
            chart_name=os.path.basename(chart_path),
            pdf_name=pdf_name,
            device=str(device).upper(),
            logs=logs
        )
    return render_template_string(predict_html)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route("/heatmaps/<chart_name>")
def heatmap(chart_name):
    return send_from_directory(HEATMAP_FOLDER, chart_name)

@app.route("/download/<pdf_name>")
def download_pdf(pdf_name):
    return send_from_directory(LOG_FOLDER, pdf_name, as_attachment=True)

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("welcome"))

# ======================================================
# 8️⃣ Run with ngrok
# ======================================================
if __name__ == "__main__":
    public_url = ngrok.connect(5000)
    print("🌍 Public URL:", public_url)
    app.run(port=5000)
