"""
Face Alert System - Streamlit Frontend
Detects faces via YOLO, tracks dwell time, sends Twilio email alerts after 1 minute.
"""

import streamlit as st
import cv2
import numpy as np
import time
import threading
import queue
from PIL import Image
import io
import base64

# --- Page Config ---
st.set_page_config(
    page_title="Face Alert System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
#.stapp #sets dark background #0a0e1a for entire page
#.main-header #the blue glowing title box at the top
#.main-header #the stat boxes (Total Detected, Active, etc.)
#.aler-item #red-bordered alert log entries
#.log-item ##green-bordered system log entries
#.person-card #card for each detected person, turns orange/red when warning/alert
#.badge-active ##colored pill labels on person cards
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}
.stApp {
    background: #0a0e1a;   
    color: #e0e8ff;
}
.main-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #1a2a3a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 0 30px rgba(0, 120, 255, 0.15);
}

.main-header h1 {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 2rem;
    margin: 0;
    text-shadow: 0 0 20px rgba(0, 212, 255, 0.5);
    letter-spacing: 2px;
}

.main-header p {
    color: #7a9bbf;
    margin: 0.3rem 0 0 0;
    font-size: 0.9rem;
    letter-spacing: 1px;
}
.metric-card {
    background: #0d1b2a;
    border: 1px solid #1e3a5f;
    border-radius: 6px;
    padding: 1rem;
    text-align: center;
    box-shadow: 0 0 15px rgba(0, 100, 200, 0.1);
}

.metric-card .value {
    font-family: 'Share Tech Mono', monospace;
    font-size: 2rem;
    color: #00d4ff;
    font-weight: bold;
}

.metric-card .label {
    color: #7a9bbf;
    font-size: 0.8rem;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.alert-item {
    background: #1a0a0a;
    border-left: 3px solid #ff4444;
    border-radius: 4px;
    padding: 0.6rem 1rem;
    margin: 0.4rem 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #ff9999;
}

.log-item {
    background: #0a1a0a;
    border-left: 3px solid #00ff88;
    border-radius: 4px;
    padding: 0.5rem 1rem;
    margin: 0.3rem 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #88ffbb;
}
.person-card {
    background: #0d1b2a;
    border: 1px solid #1e3a5f;
    border-radius: 6px;
    padding: 0.8rem;
    margin: 0.4rem 0;
}

.person-card.warning {
    border-color: #ff6600;
    background: #1a1000;
    box-shadow: 0 0 10px rgba(255, 100, 0, 0.2);
}

.person-card.alert {
    border-color: #ff0000;
    background: #1a0000;
    box-shadow: 0 0 15px rgba(255, 0, 0, 0.3);
    animation: pulse-red 1s infinite;
}

@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 15px rgba(255, 0, 0, 0.3); }
    50% { box-shadow: 0 0 25px rgba(255, 0, 0, 0.6); }
}

.status-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 3px;
    font-size: 0.7rem;
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 1px;
}

.badge-active { background: #003300; color: #00ff88; border: 1px solid #00ff88; }
.badge-warning { background: #331a00; color: #ff9900; border: 1px solid #ff9900; }
.badge-alerted { background: #330000; color: #ff4444; border: 1px solid #ff4444; }

div[data-testid="stSidebar"] {
    background: #080d18;
    border-right: 1px solid #1e3a5f;
}

.stButton > button {
    background: linear-gradient(135deg, #003d7a, #0055aa);
    color: #00d4ff;
    border: 1px solid #0077cc;
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 1px;
    border-radius: 4px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0055aa, #0077cc);
    box-shadow: 0 0 15px rgba(0, 120, 255, 0.4);
    color: #ffffff;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: #0d1b2a;
    border: 1px solid #1e3a5f;
    color: #e0e8ff;
    font-family: 'Share Tech Mono', monospace;
}

.section-title {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 0.85rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

.db-row {
    background: #0d1b2a;
    border: 1px solid #1e3a5f;
    border-radius: 4px;
    padding: 0.6rem 1rem;
    margin: 0.3rem 0;
    display: flex;
    justify-content: space-between;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
}
</style>
""", unsafe_allow_html=True)#means "allow raw HTML/CSS" — needed because Streamlit normally blocks it for security.

# --- Imports for core system ---
from database import DatabaseManager
from detector import FaceDetector
from tracker import DwellTracker
from notifier import AlertNotifier
from config import Config

# ─── Session State Init ───────────────────────────────────────────────────────
if "camera_running" not in st.session_state: #True/False — is camera on right now?
    st.session_state.camera_running = False
if "alert_log" not in st.session_state: # list of alert messages shown in red
    st.session_state.alert_log = []
if "system_log" not in st.session_state: #list of system messages shown in green
    st.session_state.system_log = []
if "active_persons" not in st.session_state: #dictionary of currently detected faces
    st.session_state.active_persons = {}
if "frame_queue" not in st.session_state: #unused queue (leftover)
    st.session_state.frame_queue = queue.Queue(maxsize=2)
if "stats" not in st.session_state: #counters for detected/alerts/emails
    st.session_state.stats = {"total_detected": 0, "total_alerts": 0, "emails_sent": 0}


def add_log(msg, level="INFO"):
    ts = time.strftime("%H:%M:%S") #Get current time as "14:35:22"
    entry = f"[{ts}] [{level}] {msg}"
    if level == "ALERT":
        st.session_state.alert_log.insert(0, entry) #Add to TOP of alert list
        if len(st.session_state.alert_log) > 50:
            st.session_state.alert_log.pop()    # Keep max 50 entries
    else:
        st.session_state.system_log.insert(0, entry) # # Add to TOP of system list
        if len(st.session_state.system_log) > 100:
            st.session_state.system_log.pop()


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>⬡ FACE ALERT SYSTEM</h1>
    <p>YOLO Detection · Face Embedding · Dwell Monitoring · Automated Alerts</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar: Configuration ───────────────────────────────────────────────────
cfg = Config() # Load settings from config.json
with st.sidebar:
    st.markdown("""<div style="font-size:0.75rem;color:var(--text-color,#7a9bbf);
    background:#0d1b2a;border:1px solid #1e3a5f;border-radius:6px;padding:0.7rem;margin-bottom:0.8rem">
    <b style="color:#00d4ff">Twilio SMS Alerts</b><br>
    Get credentials at <b>console.twilio.com</b><br>
    Store phone numbers in E.164 format:<br>
    <b>+919876543210</b> (India) &nbsp;|&nbsp; <b>+12025551234</b> (US)
    </div>""", unsafe_allow_html=True)

    twilio_sid    = st.text_input("Account SID",    value=cfg.get("TWILIO_ACCOUNT_SID", ""),  placeholder="ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
    twilio_token  = st.text_input("Auth Token",     value=cfg.get("TWILIO_AUTH_TOKEN",  ""),  placeholder="your_auth_token", type="password")
    twilio_from   = st.text_input("From Number",    value=cfg.get("TWILIO_FROM_NUMBER", ""),  placeholder="+12025551234")

    if st.button("Test Connection", use_container_width=True):
        from notifier import AlertNotifier as _AN
        ok, msg = _AN(
            account_sid=twilio_sid,
            auth_token=twilio_token,
            from_number=twilio_from,
        ).test_connection()
        if ok:
            st.success(msg)
        else:
            st.error(msg)
    
    st.markdown('<div class="section-title">⏱ Detection Settings</div>', unsafe_allow_html=True)
    dwell_threshold = st.slider("Alert Threshold (seconds)", 10, 300, cfg.DWELL_THRESHOLD_SECONDS, 5)
    similarity_thresh = st.slider("Face Match Threshold", 0.3, 0.9, cfg.FACE_SIMILARITY_THRESHOLD, 0.05)
    yolo_conf = st.slider("YOLO Confidence", 0.1, 0.9, cfg.YOLO_CONFIDENCE, 0.05)
    camera_id = st.number_input("Camera Index", 0, 5, 0)

    st.markdown('<div class="section-title">Save Config</div>', unsafe_allow_html=True)
    if st.button("Save Configuration"):
        cfg.update(
            twilio_account_sid=twilio_sid,
            twilio_auth_token=twilio_token,
            twilio_from_number=twilio_from,
            dwell_threshold=dwell_threshold,
            similarity_thresh=similarity_thresh,
            yolo_conf=yolo_conf,
        )
        st.success("Configuration saved!")

    st.markdown("---")
    st.markdown('<div class="section-title">System Status</div>', unsafe_allow_html=True)
    
    db = DatabaseManager()
    person_count = db.get_person_count()
    st.metric("Registered Persons", person_count)
    st.metric("Alert Threshold", f"{dwell_threshold}s")


# ─── Main Tabs ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["LIVE MONITOR", "DATABASE", "LOGS", "SETUP GUIDE"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: LIVE MONITOR
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_feed, col_panel = st.columns([3, 2]) #left is 3 units wide, right is 2 units wide

    with col_feed:
        st.markdown('<div class="section-title">Live Camera Feed</div>', unsafe_allow_html=True)
        
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
        with ctrl_col1:
            start_btn = st.button("▶ START", key="start", use_container_width=True)
        with ctrl_col2:
            stop_btn = st.button("⏹ STOP", key="stop", use_container_width=True)
        with ctrl_col3:
            snapshot_btn = st.button("📸 SNAPSHOT", key="snap", use_container_width=True)

        video_placeholder = st.empty()
        status_placeholder = st.empty()

    with col_panel:
        st.markdown('<div class="section-title">Active Detections</div>', unsafe_allow_html=True)
        persons_placeholder = st.empty()

        st.markdown('<div class="section-title">Recent Alerts</div>', unsafe_allow_html=True)
        alerts_placeholder = st.empty()

    # Metrics Row
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    metrics_placeholders = [m1.empty(), m2.empty(), m3.empty(), m4.empty()]

    def render_metrics():
        for ph in metrics_placeholders:
            ph.empty()
        with metrics_placeholders[0]:
            st.markdown(f"""<div class="metric-card">
                <div class="value">{st.session_state.stats['total_detected']}</div>
                <div class="label">Total Detected</div>
            </div>""", unsafe_allow_html=True)
        with metrics_placeholders[1]:
            st.markdown(f"""<div class="metric-card">
                <div class="value">{len(st.session_state.active_persons)}</div>
                <div class="label">Currently Active</div>
            </div>""", unsafe_allow_html=True)
        with metrics_placeholders[2]:
            st.markdown(f"""<div class="metric-card">
                <div class="value">{st.session_state.stats['total_alerts']}</div>
                <div class="label">Alerts Triggered</div>
            </div>""", unsafe_allow_html=True)
        with metrics_placeholders[3]:
            st.markdown(f"""<div class="metric-card">
                <div class="value">{st.session_state.stats['emails_sent']}</div>
                <div class="label">Notification Sent</div>
            </div>""", unsafe_allow_html=True)

    def render_persons():
        # Loops through st.session_state.active_persons dictionary
        # For each person builds an HTML card showing:
        #   - Name (🔗 if matched, ❓ if unknown)
        #   - Phone number and elapsed seconds
        #   - A colored progress bar (blue→orange→red as time increases)
        #   - Badge: ACTIVE / WARNING / ALERTED
        html = ""
        for tid, info in list(st.session_state.active_persons.items()):
            elapsed = int(info.get("elapsed", 0) or 0)
            name = str(info.get("name") or f"ID-{tid}")
            email = str(info.get("email")) if info.get("email") else None
            alerted = bool(info.get("alerted", False))
            matched = info.get("matched", False)

            if alerted:
                card_cls = "person-card alert"
                badge = '<span class="status-badge badge-alerted">ALERTED</span>'
            elif elapsed > dwell_threshold * 0.7:
                card_cls = "person-card warning"
                badge = '<span class="status-badge badge-warning">WARNING</span>'
            else:
                card_cls = "person-card"
                badge = '<span class="status-badge badge-active">ACTIVE</span>'

            bar_pct = min(100, int(elapsed / dwell_threshold * 100))
            bar_color = "#ff4444" if alerted else ("#ff9900" if bar_pct > 70 else "#00d4ff")

            html += f"""<div class="{card_cls}">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                    <span style="font-family:'Share Tech Mono',monospace;color:#00d4ff;font-size:0.85rem">
                        {'🔗 ' if matched else '❓ '}{name}
                    </span>{badge}
                </div>
                <div style="font-size:0.75rem;color:#7a9bbf;font-family:'Share Tech Mono',monospace">
                    {('📧 ' + str(email)) if matched else 'Not in DB'} · {elapsed}s
                </div>
                <div style="background:#0a0e1a;border-radius:2px;height:4px;margin-top:6px;overflow:hidden">
                    <div style="background:{bar_color};width:{bar_pct}%;height:100%;border-radius:2px;
                         transition:width 0.5s;box-shadow:0 0 6px {bar_color}"></div>
                </div>
            </div>"""

        if not html:
            html = '<div style="color:#3a5a7a;font-family:\'Share Tech Mono\',monospace;font-size:0.8rem;padding:1rem;text-align:center">NO ACTIVE DETECTIONS</div>'

        persons_placeholder.markdown(html, unsafe_allow_html=True)

    def render_alerts():
        html = ""
        for entry in st.session_state.alert_log[:8]:
            html += f'<div class="alert-item">{entry}</div>'
        if not html:
            html = '<div style="color:#3a5a7a;font-family:\'Share Tech Mono\',monospace;font-size:0.8rem;padding:0.5rem">NO ALERTS YET</div>'
        alerts_placeholder.markdown(html, unsafe_allow_html=True)

    # ── Camera Loop (important)──────────────────────────────────────────────────────────
    if start_btn:
        st.session_state.camera_running = True #Mark camera as on
        add_log("Camera monitoring started", "INFO")

    if stop_btn:
        st.session_state.camera_running = False #Mark camera as off
        st.session_state.active_persons = {}
        add_log("Camera monitoring stopped", "INFO")

    if st.session_state.camera_running:
        detector = FaceDetector(confidence=yolo_conf) # Face detection
        tracker = DwellTracker(threshold_seconds=dwell_threshold) # Time tracking
        notifier = AlertNotifier( #SMS sending
            account_sid=twilio_sid,
            auth_token=twilio_token,
            from_number=twilio_from,
        )
        db_inst = DatabaseManager()  # Database access

        status_placeholder.markdown( 
            '<div style="color:#00ff88;font-family:\'Share Tech Mono\',monospace;font-size:0.8rem">'
            'SYSTEM ONLINE — Initializing camera...</div>',
            unsafe_allow_html=True
        )

        cap = cv2.VideoCapture(int(camera_id)) # Keep looping until STOP clicked
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640) # Set resolution to 640x480
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 20)

        if not cap.isOpened():
            st.error("❌ Cannot open camera. Check camera index in sidebar.")
            st.session_state.camera_running = False
        else:
            frame_count = 0
            snapshot_saved = None

            while st.session_state.camera_running:  # Keep looping until STOP clicked
                ret, frame = cap.read()  # Read one frame from camera
                if not ret:
                    add_log("Frame read failed", "WARN")
                    time.sleep(0.1)
                    continue

                frame_count += 1

                # ── Detect + Track ────────────────────────────────────────
                detections = detector.detect(frame)  # Send frame to YOLO → get back list of detected faces  # Each detection: {track_id, bbox, embedding, face_crop}

                tracker.update(detections) # Tell tracker which faces are visible this frame # Updates elapsed time for each track ID
                active = tracker.get_active()

                # ── Match against DB & trigger alerts ─────────────────────
                persons_info = {}
                for tid, tdata in active.items():
                    elapsed = tdata["elapsed"]
                    embedding = tdata.get("embedding")
                    alerted = tdata.get("alerted", False)
                    matched_person = None

                    if embedding is not None:
                        matched_person = db_inst.find_matching_person(
                            embedding, threshold=similarity_thresh
                        )

                    name = matched_person["name"] if matched_person else f"UNKNOWN-{tid}"
                    email = matched_person["email"] if matched_person else None
                    pid = matched_person["id"] if matched_person else None

                    persons_info[tid] = {
                        "name": name,
                        "email": email,
                        "elapsed": elapsed,
                        "alerted": alerted,
                        "matched": matched_person is not None,
                    }

                    # ── Alert logic ───────────────────────────────────────
                    if elapsed >= dwell_threshold and not alerted and email:
                        success = notifier.send_warning_email(
                            to_email=email,
                            person_name=name,
                            elapsed_seconds=int(elapsed),
                            person_id=pid,
                        )
                        tracker.mark_alerted(tid)
                        persons_info[tid]["alerted"] = True
                        st.session_state.stats["total_alerts"] += 1

                        if success:
                            st.session_state.stats["emails_sent"] += 1
                            msg = f"ALERT SENT → {name} ({email}) — {int(elapsed)}s"
                            add_log(msg, "ALERT")
                        else:
                            add_log(f"EMAIL FAILED → {name} ({email})", "ALERT")

                    elif elapsed >= dwell_threshold and not alerted and not email:
                        tracker.mark_alerted(tid)
                        add_log(f"Dwell threshold reached for UNKNOWN person (no email)", "WARN")

                st.session_state.active_persons = persons_info
                st.session_state.stats["total_detected"] = tracker.total_seen

                # ── Draw Annotations ──────────────────────────────────────
                annotated = detector.draw_annotations(frame, active, persons_info, dwell_threshold)

                # ── Snapshot ──────────────────────────────────────────────
                if snapshot_btn and snapshot_saved is None:
                    snap_path = f"/tmp/snapshot_{int(time.time())}.jpg"
                    cv2.imwrite(snap_path, annotated)
                    snapshot_saved = snap_path
                    add_log(f"Snapshot saved: {snap_path}", "INFO")

                # ── Display ───────────────────────────────────────────────
                frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(frame_rgb)

                # Encode to JPEG for fast display
                buf = io.BytesIO()
                img_pil.save(buf, format="JPEG", quality=85)
                buf.seek(0)

                video_placeholder.image(buf, channels="RGB", use_container_width=True)

                # ── Update UI panels ──────────────────────────────────────
                if frame_count % 5 == 0:
                    render_persons()
                    render_alerts()
                    render_metrics()

                    status_placeholder.markdown(
                        f'<div style="color:#00ff88;font-family:\'Share Tech Mono\',monospace;font-size:0.75rem">'
                        f'● ONLINE · Frame #{frame_count} · {len(active)} tracked · '
                        f'{time.strftime("%H:%M:%S")}</div>',
                        unsafe_allow_html=True
                    )

                time.sleep(0.03)  # ~30fps cap

            cap.release()
            video_placeholder.empty()
            status_placeholder.markdown(
                '<div style="color:#ff4444;font-family:\'Share Tech Mono\',monospace;font-size:0.8rem">'
                'SYSTEM OFFLINE</div>',
                unsafe_allow_html=True
            )
    else:
        # Static placeholder when camera is off
        video_placeholder.markdown("""
        <div style="background:#0d1b2a;border:1px dashed #1e3a5f;border-radius:8px;
                    height:400px;display:flex;align-items:center;justify-content:center;flex-direction:column;">
            <div style="font-size:4rem;margin-bottom:1rem">📷</div>
            <div style="font-family:'Share Tech Mono',monospace;color:#3a5a7a;font-size:0.9rem;
                        letter-spacing:2px">CAMERA OFFLINE</div>
            <div style="font-family:'Share Tech Mono',monospace;color:#2a4a5a;font-size:0.75rem;
                        margin-top:0.5rem">Press ▶ START to begin monitoring</div>
        </div>
        """, unsafe_allow_html=True)
        render_persons()
        render_alerts()
        render_metrics()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: DATABASE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    db = DatabaseManager()

    col_add, col_list = st.columns([1, 2])

    with col_add:
        st.markdown('<div class="section-title">Register Person</div>', unsafe_allow_html=True)

        reg_name = st.text_input("Full Name", placeholder="John Doe")
        reg_phone = st.text_input("Phone Number (E.164)", placeholder="+919876543210")
        st.markdown("**Upload Face Photo:**")
        uploaded_face = st.file_uploader("Choose image", type=["jpg", "jpeg", "png"])

        if uploaded_face:
            img_data = np.frombuffer(uploaded_face.read(), np.uint8)
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Preview", width=200)

        if st.button("Register Person", use_container_width=True):
            if not reg_name or not reg_phone:
                st.error("Name and phone number are required.")
            elif uploaded_face is None:
                st.error("Please upload a face photo.")
            else:
                # Re-read the uploaded file fresh (Streamlit buffer may be consumed)
                uploaded_face.seek(0)
                raw_bytes = uploaded_face.read()
                img_data = np.frombuffer(raw_bytes, np.uint8)
                img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

                if img is None:
                    st.error("Could not decode the image file. Try a different JPG or PNG.")
                else:
                    with st.spinner("🔍 Extracting face embedding (trying multiple detectors)..."):
                        detector_reg = FaceDetector(confidence=0.25)
                        embedding = detector_reg.extract_embedding_from_image(img) # # Convert the uploaded photo to 512 numbers

                    if embedding is None:
                        st.error(
                            "Could not extract a face embedding after trying all detectors.\n\n"
                            "**Tips to fix this:**\n"
                            "- Use a photo where the face is clearly visible and front-facing\n"
                            "- Make sure lighting is adequate (no strong backlight)\n"
                            "- Face should be at least ~100x100 pixels in the image\n"
                            "- Avoid heavy shadows, masks, or extreme angles\n"
                            "- Try a different photo (passport-style works best)"
                        )
                    else:
                        pid = db.register_person(reg_name, reg_phone, embedding)
                        st.success(f"Registered: **{reg_name}** (ID: {pid})")
                        add_log(f"Registered new person: {reg_name} [{reg_phone}]", "INFO")


        st.markdown('<div class="section-title">DB Stats</div>', unsafe_allow_html=True)
        stats = db.get_stats()
        st.metric("Total Persons", stats["total_persons"])
        st.metric("Total Alerts Logged", stats["total_alerts"])

    with col_list:
        st.markdown('<div class="section-title">Registered Persons</div>', unsafe_allow_html=True)

        persons = db.get_all_persons()

        if not persons:
            st.markdown('<div style="color:#3a5a7a;font-family:\'Share Tech Mono\',monospace;padding:2rem;text-align:center">NO PERSONS REGISTERED</div>', unsafe_allow_html=True)
        else:
            search = st.text_input("🔍 Search", placeholder="Search by name or phone number...")
            
            for p in persons:
                if search and search.lower() not in p["name"].lower() and search.lower() not in p["email"].lower():
                    continue

                col_info, col_action = st.columns([4, 1])
                with col_info:
                    st.markdown(f"""
                    <div class="db-row">
                        <div>
                            <span style="color:#00d4ff">#{p['id']:03d}</span>
                            <span style="color:#e0e8ff;margin-left:1rem">{p['name']}</span>
                            <span style="color:#7a9bbf;margin-left:1rem;font-size:0.75rem">{p['email']}</span>
                        </div>
                        <div style="color:#3a5a7a;font-size:0.7rem">{p['created_at']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_action:
                    if st.button("🗑", key=f"del_{p['id']}", help="Delete person"):
                        db.delete_person(p["id"])
                        st.rerun()

        st.markdown('<div class="section-title">📋 Alert History</div>', unsafe_allow_html=True)
        alert_history = db.get_alert_history(limit=20)
        if alert_history:
            for a in alert_history:
                st.markdown(f"""
                <div class="alert-item">
                    [{a['timestamp']}] {a['person_name']} · {a['email']} · Dwell: {a['dwell_seconds']}s
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#3a5a7a;font-size:0.8rem;padding:0.5rem">No alert history yet.</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: LOGS
# ═════════════════════════════════════════════════════════════════════════════════════════════
with tab3:
    col_sys, col_alert = st.columns(2)

    with col_sys:
        st.markdown('<div class="section-title">System Log</div>', unsafe_allow_html=True)
        if st.button("🗑 Clear System Log"):
            st.session_state.system_log = []
        for entry in st.session_state.system_log[:40]:
            st.markdown(f'<div class="log-item">{entry}</div>', unsafe_allow_html=True)

    with col_alert:
        st.markdown('<div class="section-title">Alert Log</div>', unsafe_allow_html=True)
        if st.button("🗑 Clear Alert Log"):
            st.session_state.alert_log = []
        for entry in st.session_state.alert_log[:40]:
            st.markdown(f'<div class="alert-item">{entry}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: SETUP GUIDE
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("""
    <div style="font-family:'Rajdhani',sans-serif;color:#e0e8ff;line-height:1.8">
    
    <h3 style="color:#00d4ff;font-family:'Share Tech Mono',monospace;letter-spacing:2px">INSTALLATION GUIDE</h3>
    
    <h4 style="color:#00d4ff">1. Install Dependencies</h4>
    <pre style="background:#0d1b2a;border:1px solid #1e3a5f;padding:1rem;border-radius:6px;
                font-family:'Share Tech Mono',monospace;color:#88ffbb;font-size:0.85rem">
pip install -r requirements.txt</pre>
    
    <h4 style="color:#00d4ff">2. Twilio Setup (for Email Alerts)</h4>
    <ul style="color:#b0c8e8">
        <li>Create a free account at <strong>sendgrid.com</strong> (Twilio's email service)</li>
        <li>Go to Settings → API Keys → Create API Key</li>
        <li>Verify your sender email address</li>
        <li>Enter your Account SID and Auth Token in the sidebar</li>
        <li>Set the "From Email" to your verified sender email</li>
    </ul>
    
    <h4 style="color:#00d4ff">3. Register Persons in Database</h4>
    <ul style="color:#b0c8e8">
        <li>Go to the <strong>DATABASE</strong> tab</li>
        <li>Upload a clear face photo + enter name + email</li>
        <li>Click Register — the face embedding is stored in SQLite</li>
    </ul>
    
    <h4 style="color:#00d4ff">4. Start Monitoring</h4>
    <ul style="color:#b0c8e8">
        <li>Go to <strong>LIVE MONITOR</strong> tab</li>
        <li>Configure camera index (0 = default webcam)</li>
        <li>Set alert threshold (default: 60 seconds)</li>
        <li>Click <strong>▶ START</strong></li>
    </ul>
    
    <h4 style="color:#00d4ff">How It Works</h4>
    <ol style="color:#b0c8e8">
        <li>YOLOv8 detects faces in each frame with a unique tracking ID</li>
        <li>Face embeddings are extracted using DeepFace (FaceNet512)</li>
        <li>Each unique track ID's dwell time is measured from first appearance</li>
        <li>When dwell time exceeds threshold, embedding is matched against SQLite DB</li>
        <li>If matched, a Twilio SendGrid warning email is sent to the person</li>
        <li>Alert is logged in database; each person is alerted only ONCE per session</li>
    </ol>

    <h4 style="color:#00d4ff">config.env Template</h4>
    <pre style="background:#0d1b2a;border:1px solid #1e3a5f;padding:1rem;border-radius:6px;
                font-family:'Share Tech Mono',monospace;color:#88ffbb;font-size:0.85rem">
TWILIO_ACCOUNT_SID=your_sendgrid_api_key
TWILIO_AUTH_TOKEN=your_sendgrid_api_key  
TWILIO_FROM_EMAIL=verified@yourdomain.com
DWELL_THRESHOLD_SECONDS=60
FACE_SIMILARITY_THRESHOLD=0.55
YOLO_CONFIDENCE=0.5</pre>
    
    </div>
    """, unsafe_allow_html=True)
