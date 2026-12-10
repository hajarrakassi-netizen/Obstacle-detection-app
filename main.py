import io
import os
import queue
import threading
import time
import cv2
import numpy as np
import pygame
import speech_recognition as sr
from google import genai
from gtts import gTTS
from PIL import Image
from ultralytics import YOLO
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

# ==========================================
# 1. CONFIGURATION & API SETUP
# ==========================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "GEMINI_API_KEY")
ai_client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL = "gemini-3.8-flash"

ARABIC_NAMES = {
    "person": "شخص",
    "bicycle": "دراجة",
    "car": "سيارة",
    "motorcycle": "دراجة نارية",
    "bus": "حافلة",
    "truck": "شاحنة",
    "chair": "كرسي",
    "couch": "أريكة",
    "bed": "سرير",
    "dining table": "طاولة",
    "door": "باب",
    "tv": "تلفاز",
    "laptop": "حاسوب",
    "cell phone": "هاتف",
    "bottle": "قارورة",
    "cup": "كوب",
    "backpack": "حقيبة",
    "dog": "كلب",
    "stairs": "درج",
    "wall": "حائط",
    "barrier": "حاجز طويل",
    "closet": "خزانة",
}

# ==========================================
# 2. AUDIO & SPEECH ENGINE (THREAD-SAFE)
# ==========================================
pygame.mixer.init()
speech_queue = queue.Queue()
audio_cache = {}
cache_lock = threading.Lock()
is_speaking = threading.Event()
mic_status = "MIC: STARTING"

def get_arabic_audio(text):
    """Generates Arabic audio from text and caches short alerts."""
    with cache_lock:
        if text not in audio_cache:
            tts = gTTS(text=text, lang="ar", slow=False)
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            if len(text) < 50:
                audio_cache[text] = fp.getvalue()
            else:
                fp.seek(0)
                return fp
        audio_bytes = audio_cache[text]

    audio_stream = io.BytesIO(audio_bytes)
    audio_stream.seek(0)
    return audio_stream

def speech_worker(stop_event):
    """Background thread that plays queued Arabic voice alerts and answers."""
    while not stop_event.is_set():
        try:
            priority, text = speech_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        try:
            is_speaking.set()
            audio_stream = get_arabic_audio(text)
            pygame.mixer.music.load(audio_stream, namehint="mp3")
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy() and not stop_event.is_set():
                time.sleep(0.05)
        except Exception as e:
            print(f"[Audio Error]: {e}")
        finally:
            is_speaking.clear()
            speech_queue.task_done()

def speak(text, priority=2):
    """Priority 1 = Urgent/AI Answer, Priority 2 = Normal Obstacle Alert."""
    if priority == 1:
        while not speech_queue.empty():
            try:
                speech_queue.get_nowait()
                speech_queue.task_done()
            except queue.Empty:
                break
    speech_queue.put((priority, text))

# ==========================================
# 3. WALL, TALL BARRIER & STEP-BY-STEP STAIRS
# ==========================================
def analyze_structural_hazards(frame, left_bound, right_bound):
    """
    Detects flat walls/barriers and counts visible stair steps + direction (up/down).
    Returns: (hazard_type, step_count, stair_direction)
    """
    roi = frame[:, left_bound:right_bound]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    h, w = edges.shape
    total_pixels = max(h * w, 1)
    edge_density = np.count_nonzero(edges) / total_pixels

    # 1. Wall / Blank Tall Barrier Detection
    std_dev = np.std(gray)
    if edge_density < 0.015 and std_dev < 35:
        return "wall", 0, None

    # 2. Stairs Detection (stacked horizontal edges)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=60, minLineLength=w * 0.4, maxLineGap=20
    )
    if lines is not None:
        horizontal_lines = []
        for line in lines:
            x1, y1, x2, y2 = line.reshape(-1)
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi)
            if angle < 10:
                length = abs(x2 - x1)
                mid_y = (y1 + y2) // 2
                horizontal_lines.append((mid_y, length))

        horizontal_lines.sort(key=lambda item: item[0])
        distinct_steps = []
        for y, length in horizontal_lines:
            if not distinct_steps or abs(y - distinct_steps[-1][0]) > 18:
                distinct_steps.append((y, length))

        if len(distinct_steps) >= 4:
            top_y = distinct_steps[0][0]
            direction = "down" if top_y > h * 0.45 else "up"
            return "stairs", len(distinct_steps), direction

    return None, 0, None

# ==========================================
# 4. VISION-ENABLED CONVERSATIONAL AI
# ==========================================
current_scene_objects = set()
latest_frame = None
scene_lock = threading.Lock()

def ask_gemini_with_vision(user_question):
    """
    Sends the user's Arabic question + the LIVE CAMERA IMAGE to Gemini
    so it can guide to shops, read computer screens, and describe surroundings.
    """
    with scene_lock:
        visible_ar = [ARABIC_NAMES.get(obj, obj) for obj in current_scene_objects]
        frame_copy = latest_frame.copy() if latest_frame is not None else None

    scene_context = (
        f"الأشياء التي رصدتها الكاميرا: {', '.join(visible_ar)}."
        if visible_ar
        else "لا توجد عوائق محددة مرصودة."
    )

    prompt = (
        f"أنت صديق ورفيق إنساني ذكي ترافق شخصاً كفيفاً وتساعده في يومه بالاعتماد على صورة الكاميرا المرفقة. "
        f"تحدث معه باللغة العربية بأسلوب دافئ، طبيعي، ومطمئن كإنسان حقيقي بجانبه، وبدون أي رموز أو تنسيق.\n"
        f"اتبع هذه التعليمات بدقة حسب سؤال المستخدم:\n"
        f"1. إذا سأل عن مكان معين أو يريد دخول محل أو باب: صف له الموقع الدقيق والاتجاه بالخطوات أو بالساعة (مثلاً: باب المحل على يمينك بزاوية بسيطة على بعد ثلاث خطوات تقريباً).\n"
        f"2. إذا سأل عن شاشة حاسوب أو هاتف أو ما الصفحة المفتوحة: اقرأ عنوان الصفحة أو التطبيق الظاهر على الشاشة وأخبره بما هو معروض بوضوح واختصار.\n"
        f"3. لأي سؤال آخر: أجب بوضوح واختصار (جملتين إلى ثلاث جمل كحد أقصى).\n"
        f"معلومات إضافية من المستشعرات: {scene_context}\n"
        f"سؤال المستخدم: {user_question}"
    )

    contents = [prompt]
    if frame_copy is not None:
        rgb_frame = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        contents.append(pil_img)

    try:
        response = ai_client.models.generate_content(
            model="gemini-3.8-flash",
            contents=contents,
        )
        return response.text.strip()
    except Exception as e:
        print(f"[Gemini API Error]: {e}")
        if visible_ar:
            return f"تعذر الاتصال بالإنترنت، لكن الكاميرا ترى أمامك: {' و '.join(visible_ar)}."
        return "عذراً، حدث خطأ في الاتصال بالإنترنت. تأكد من الشبكة وحاول مجدداً."

def voice_listener_worker(stop_event):
    """Continuously listens to the microphone without blocking camera or audio."""
    global mic_status
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = True

    try:
        mic = sr.Microphone()
    except Exception as e:
        mic_status = "MIC: ERROR"
        print(f"[Microphone Error]: Could not access microphone: {e}")
        return

    with mic as source:
        recognizer.adjust_for_ambient_noise(source, duration=1.0)

    while not stop_event.is_set():
        if is_speaking.is_set():
            mic_status = "MIC: PAUSED (SPEAKING)"
            time.sleep(0.2)
            continue

        try:
            mic_status = "MIC: LISTENING"
            with mic as source:
                audio = recognizer.listen(source, timeout=3, phrase_time_limit=7)

            mic_status = "MIC: PROCESSING"
            user_text = recognizer.recognize_google(audio, language="ar-SA")
            print(f"[User Asked]: {user_text}")

            if user_text.strip() in ["ماذا أمامي", "شنو قدامي", "ايش قدامي"]:
                with scene_lock:
                    items = [ARABIC_NAMES.get(o, o) for o in current_scene_objects]
                if items:
                    speak("أمامك: " + " و ".join(items), priority=1)
                else:
                    speak("الطريق أمامك يبدو خالياً حالياً.", priority=1)
            else:
                speak("حسناً، دعني أنظر وأجيبك.", priority=1)
                ai_reply = ask_gemini_with_vision(user_text)
                print(f"[AI Reply]: {ai_reply}")
                speak(ai_reply, priority=1)

        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            continue
        except Exception as e:
            print(f"[Speech Recognition Error]: {e}")
            time.sleep(0.5)

        

# ==========================================
# 5. MAIN VISION, STAIR TRACKER & LOOP
# ==========================================
def compute_threat_score(area_ratio, y2, height):
    bottom_ratio = y2 / max(height, 1)
    return (area_ratio * 0.75) + (bottom_ratio * 0.25)

def main():
    global latest_frame
    stop_event = threading.Event()

    tts_thread = threading.Thread(
        target=speech_worker, args=(stop_event,), daemon=True
    )
    tts_thread.start()

    mic_thread = threading.Thread(
        target=voice_listener_worker, args=(stop_event,), daemon=True
    )
    mic_thread.start()

    speak("تم تشغيل المساعد الذكي. أنا معك أراقب الطريق وأستمع لأسئلتك.", priority=1)

    model = YOLO("yolov8n.pt")
    # البحث التلقائي عن كاميرا USB الخارجية (رقم 1 أو 2) ثم العودة للمدمجة (0)
    cap = None
    for cam_index in [1, 2, 0]:  # تحقق من الكاميرات في هذا الترتيب
        temp_cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            ret, _ = temp_cap.read()
            if ret:
                cap = temp_cap
                print(f"[Camera]: تم الاتصال بالكاميرا رقم {cam_index}")
                break
        temp_cap.release()

    if cap is None:
        print("[Camera Error]: لم يتم العثور على أي كاميرا متصلة!")
        return

    last_spoken_time = 0
    last_spoken_text = None
    REPEAT_INTERVAL = 3.0
    prev_time = 0

    on_stairs = False
    stair_missing_frames = 0
    last_step_announce_time = 0
    last_reported_steps = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            height, width, _ = frame.shape
            left_bound = int(width * 0.28)
            right_bound = int(width * 0.72)

            results = model(frame, verbose=False)
            front_obstacles = []
            detected_this_frame = set()

            # A. Object Detection via YOLO
            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf < 0.50:
                        continue

                    class_id = int(box.cls[0])
                    en_label = model.names[class_id].lower()
                    detected_this_frame.add(en_label)

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_center_x = (x1 + x2) // 2
                    box_height_ratio = (y2 - y1) / max(height, 1)
                    box_area = max(0, x2 - x1) * max(0, y2 - y1)
                    area_ratio = box_area / max(width * height, 1)
                    threat_score = compute_threat_score(area_ratio, y2, height)

                    in_front_lane = (
                        (left_bound < box_center_x < right_bound)
                        or not (x2 <= left_bound or x1 >= right_bound)
                    ) and (area_ratio > 0.08 or threat_score > 0.26)

                    if in_front_lane:
                        ar_name = ARABIC_NAMES.get(en_label, "عائق")

                        if box_height_ratio > 0.75 and area_ratio > 0.35:
                            urgency_ar = f"انتبه، {ar_name} أو حاجز طويل يسد الطريق"
                            box_color = (0, 0, 255)
                        elif area_ratio > 0.30 or threat_score > 0.45:
                            urgency_ar = f"انتبه، {ar_name} قريب جداً"
                            box_color = (0, 0, 255)
                        else:
                            urgency_ar = f"{ar_name} أمامك"
                            box_color = (0, 165, 255)

                        front_obstacles.append((threat_score, urgency_ar))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                        cv2.putText(
                            frame,
                            f"{en_label} ({conf:.2f})",
                            (x1, max(y1 - 10, 55)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            box_color,
                            2,
                        )

            # B. Structural Hazard & Step-by-Step Stair Tracking
            hazard_type, step_count, stair_dir = analyze_structural_hazards(
                frame, left_bound, right_bound
            )
            current_time = time.time()

            if hazard_type == "wall":
                detected_this_frame.add("wall")
                front_obstacles.append((0.85, "انتبه، أمامك حائط أو حاجز طويل"))
                cv2.putText(
                    frame,
                    "HAZARD: WALL / BARRIER",
                    (left_bound + 10, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    3,
                )

            elif hazard_type == "stairs":
                detected_this_frame.add("stairs")
                stair_missing_frames = 0
                dir_ar = "للأعلى" if stair_dir == "up" else "للأسفل"

                if not on_stairs:
                    on_stairs = True
                    last_reported_steps = step_count
                    last_step_announce_time = current_time
                    stair_msg = (
                        f"انتبه، يوجد درج {dir_ar} أمامك، حوالي {step_count} درجات. اصعد بحذر"
                        if stair_dir == "up"
                        else f"انتبه، يوجد درج {dir_ar} أمامك، حوالي {step_count} درجات. انزل بحذر"
                    )
                    front_obstacles.append((0.90, stair_msg))
                else:
                    if (current_time - last_step_announce_time > 2.2) or (
                        step_count != last_reported_steps
                        and current_time - last_step_announce_time > 1.3
                    ):
                        last_step_announce_time = current_time
                        last_reported_steps = step_count
                        if step_count <= 2:
                            step_msg = "اقتربت من النهاية، باقي خطوتان فقط"
                        else:
                            step_msg = f"تابع المشي، متبقي تقريباً {step_count} درجات"
                        front_obstacles.append((0.90, step_msg))

                cv2.putText(
                    frame,
                    f"STAIRS ({stair_dir.upper()}): ~{step_count} STEPS",
                    (left_bound + 10, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    3,
                )

            else:
                if on_stairs:
                    stair_missing_frames += 1
                    if stair_missing_frames >= 12:
                        on_stairs = False
                        stair_missing_frames = 0
                        if not is_speaking.is_set():
                            speak("انتهى الدرج، الأرض مستوية أمامك الآن.", priority=1)

            # Update shared scene state and latest camera frame for Gemini Vision
            with scene_lock:
                current_scene_objects.clear()
                current_scene_objects.update(detected_this_frame)
                latest_frame = frame.copy()

            # C. Trigger Audio Warnings
            if front_obstacles:
                front_obstacles.sort(reverse=True, key=lambda item: item[0])
                top_message = front_obstacles[0][1]

                should_speak = (
                    (top_message != last_spoken_text)
                    and (current_time - last_spoken_time > 1.2)
                ) or ((current_time - last_spoken_time) > REPEAT_INTERVAL)

                if should_speak and not is_speaking.is_set():
                    speak(top_message, priority=2)
                    last_spoken_time = current_time
                    last_spoken_text = top_message
            else:
                last_spoken_text = None

            # D. Visual HUD Display
            fps = (
                int(1 / (current_time - prev_time))
                if (prev_time > 0 and current_time > prev_time)
                else 0
            )
            prev_time = current_time

            status_text = (
                "STAIR TRACKING"
                if on_stairs
                else ("OBSTACLE DETECTED" if front_obstacles else "PATH CLEAR")
            )
            status_color = (
                (0, 165, 255)
                if on_stairs
                else ((0, 0, 255) if front_obstacles else (0, 255, 0))
            )

            cv2.rectangle(frame, (0, 0), (width, 40), (30, 30, 30), -1)
            cv2.putText(
                frame,
                f"{status_text} | FPS: {fps} | {mic_status}",
                (15, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                status_color,
                2,
            )
            cv2.line(frame, (left_bound, 40), (left_bound, height), (255, 255, 0), 2)
            cv2.line(frame, (right_bound, 40), (right_bound, height), (255, 255, 0), 2)

            cv2.imshow("Blind Navigation & Voice AI", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.music.stop()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()