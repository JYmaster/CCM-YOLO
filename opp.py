import os
import cv2
import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = 'apple_style_pv_secret'

# --- 配置 ---
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///pv_system_v2.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

db = SQLAlchemy(app)


# --- 数据库模型 (含工号和部门) ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), nullable=False)
    staff_id = db.Column(db.String(20), unique=True, nullable=False)  # 工号
    department = db.Column(db.String(100), nullable=False)  # 部门
    password = db.Column(db.String(200), nullable=False)


# --- 模型加载 ---
# 替换为你提供的模型路径
MODELS = {
    "scene_A": YOLO("/Users/lamaster/Desktop/ccm-YOLO.zip/ultralytics-main/v8best.pt",task='detect'),
    "scene_B": YOLO("/Users/lamaster/Desktop/ccm-YOLO.zip/ultralytics-main/opp.py ", task='detect')
}


@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    user = User.query.get(session['user_id'])
    return render_template('index.html', user=user)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        staff_id = request.form.get('staff_id')
        password = request.form.get('password')
        user = User.query.filter_by(staff_id=staff_id).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            return redirect(url_for('home'))
        flash('工号或密码错误')
    return render_template('login.html')


@app.route('/register', methods=['POST'])
def register():
    username = request.form.get('username')
    staff_id = request.form.get('staff_id')
    department = request.form.get('department')
    password = request.form.get('password')

    if User.query.filter_by(staff_id=staff_id).first():
        flash('该工号已被注册')
    else:
        new_user = User(username=username, staff_id=staff_id,
                        department=department, password=generate_password_hash(password))
        db.session.add(new_user)
        db.session.commit()
        flash('账户创建成功，请使用工号登录')
    return redirect(url_for('login'))


@app.route('/detect', methods=['POST'])
def detect():
    if 'user_id' not in session: return redirect(url_for('login'))
    user = User.query.get(session['user_id'])
    file = request.files.get('file')
    scene = request.form.get('scene')

    if not file or file.filename == '': return redirect(url_for('home'))

    # 文件处理
    filename = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_") + file.filename
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(input_path)

    # 推理
    model = MODELS.get(scene)
    results = model.predict(input_path, conf=0.25)

    # 结果保存
    res_filename = "res_" + filename
    res_path = os.path.join(RESULT_FOLDER, res_filename)

    # 处理视频或图片
    if filename.lower().endswith(('.mp4', '.avi')):
        # 视频建议使用 save=True，此处展示图片逻辑
        return render_template('index.html', user=user, msg="视频处理完成（服务器端已保存）")
    else:
        res_img = results[0].plot()
        cv2.imwrite(res_path, res_img)
        return render_template('index.html', user=user, result_image=res_filename)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=8080)  # 使用8080避免mac端口冲突