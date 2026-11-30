# YOLOv5 道路病害与道路目标检测系统

这是一个基于 YOLOv5、Flask 和 Gunicorn 的道路目标检测网站。用户可以在电脑或手机浏览器中上传照片，也可以在 HTTPS 环境下调用手机摄像头拍照；图片上传至服务器后，由 YOLOv5 模型完成推理并返回带检测框的结果图。

线上演示：[https://road.chen-ai.xyz](https://road.chen-ai.xyz)

## 功能

- 图片上传与手机拍照检测
- YOLOv5 自定义权重推理
- 检测框、类别和置信度展示
- 返回检测数量与推理耗时
- CPU 与 CUDA 自动选择
- Flask Web 接口
- Gunicorn + systemd 后台运行
- Caddy 自动 HTTPS 与反向代理

## 工作流程

```text
浏览器拍照或选择图片
        ↓
POST /predict 上传图片
        ↓
Flask 读取并转换图片
        ↓
YOLOv5 + weights/best.pt 推理
        ↓
绘制检测框并编码为 JPEG
        ↓
浏览器显示检测结果
```

## 检测类别

模型包含 18 个类别：

| ID | 英文类别 | 中文含义 |
|---:|---|---|
| 0 | `longitudinal_repair` | 纵向修补 |
| 1 | `transverse_repair` | 横向修补 |
| 2 | `longitudinal_crack` | 纵向裂缝 |
| 3 | `traffic_cone` | 交通锥 |
| 4 | `pothole` | 坑洞 |
| 5 | `loose_surface` | 路面松散 |
| 6 | `block_repair` | 块状修补 |
| 7 | `transverse_crack` | 横向裂缝 |
| 8 | `person` | 行人 |
| 9 | `blurred_marking` | 模糊标线 |
| 10 | `network_repair` | 网状修补 |
| 11 | `road_debris` | 道路杂物 |
| 12 | `network_crack` | 网状裂缝 |
| 13 | `round_barrel` | 圆桶 |
| 14 | `square_drain_cover` | 方形排水盖 |
| 15 | `round_manhole_cover` | 圆形井盖 |
| 16 | `round_drain_cover` | 圆形排水盖 |
| 17 | `guardrail_damage` | 护栏损坏 |

## 项目结构

```text
.
├── app.py                    # 网页、上传接口和模型推理
├── weights/best.pt           # Linux 可用的道路检测权重
├── models/                   # YOLOv5 模型结构
├── utils/                    # YOLOv5 工具代码
├── hubconf.py                # PyTorch Hub 本地加载入口
├── requirements.txt          # YOLOv5 基础依赖
├── requirements-web.txt      # 网站部署依赖
└── deploy/
    ├── road-yolo.service.example
    └── Caddyfile.example
```

训练数据、虚拟环境、缓存、其他实验权重和服务器密钥不会提交到仓库。

## 本地运行

建议使用 Python 3.10。

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-web.txt
python app.py
```

Linux：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-web.txt
python app.py
```

开发服务器默认监听 `http://127.0.0.1:5000`。

## 接口

### `GET /`

返回检测网页。

### `POST /predict`

使用 `multipart/form-data` 上传图片，字段名为 `image`。

成功时返回 `image/jpeg`，并携带：

- `X-Detection-Count`：检测目标数量
- `X-Inference-Ms`：服务器推理耗时，单位毫秒

示例：

```bash
curl -X POST -F "image=@test.jpg" http://127.0.0.1:5000/predict --output result.jpg
```

## Ubuntu 服务器部署

本项目使用 Gunicorn 在服务器内部监听 `127.0.0.1:8000`，由 Caddy 对外提供 HTTPS。

```bash
sudo mkdir -p /opt/road-yolo
sudo chown "$USER":"$USER" /opt/road-yolo
git clone <你的仓库地址> /opt/road-yolo
cd /opt/road-yolo

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-web.txt
```

安装服务：

```bash
sudo cp deploy/road-yolo.service.example /etc/systemd/system/road-yolo.service
sudo systemctl daemon-reload
sudo systemctl enable --now road-yolo
sudo systemctl status road-yolo
```

复制 `deploy/Caddyfile.example` 的站点配置并将 `road.example.com` 替换为实际域名，然后执行：

```bash
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

## 服务器建议

- 2 核 2 GB 服务器使用 1 个 Gunicorn worker。
- 建议配置交换空间，避免模型加载时内存不足。
- 服务器只用于推理，不建议在无 GPU 的小型服务器上训练。
- 公网只开放 SSH、HTTP 和 HTTPS；`8000` 端口仅监听本机。
- 摄像头功能需要 HTTPS 或浏览器认可的安全上下文。

## 模型说明

`weights/best.pt` 是项目训练得到的 YOLOv5 自定义道路检测权重。仓库中的版本已处理 Windows checkpoint 路径在 Linux 上无法反序列化的问题，并用于当前 Ubuntu 部署。

## 致谢与许可

本项目基于 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) 开发。YOLOv5 源码及本仓库保留的上游文件遵循仓库内 `LICENSE` 所述的 AGPL-3.0 许可。用于闭源商业服务前，请自行评估相应许可要求。
