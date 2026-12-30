# %% [markdown]
# # 54일차: 경량화와 배포
#
# 딥러닝 8주 과정 54일차 실습 노트북이다. Fashion-MNIST 분류기를 지식 증류로 줄이고, 가중치를 int8로 양자화하고, ONNX로 내보내 PyTorch 없이 실행한 뒤, Gradio로 웹 데모를 만든다. 단계마다 정확도, 크기, 속도를 잰다.
#
# - **런타임**: CPU로 충분하다(GPU면 학습이 더 빠르다). CPU에서 전체 10분 안팎 걸린다.
# - **그래프**: Colab에는 한글 글꼴이 없어 그래프의 축 이름과 범례는 영어로 쓴다.

# %%
# Colab에서는 아래 줄의 주석을 지우고 한 번 실행한다
# !pip install -q onnx onnxruntime onnxscript gradio
import copy
import io
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, " 장치:", device)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
train_set = torchvision.datasets.FashionMNIST("data", train=True, download=True)
test_set = torchvision.datasets.FashionMNIST("data", train=False, download=True)
prep = lambda ds: ((ds.data.float() / 255 - 0.2860) / 0.3530).unsqueeze(1).to(device)
x_all, y_all = prep(train_set), train_set.targets.to(device)
x_test, y_test = prep(test_set), test_set.targets.to(device)
x_val, y_val, x_train, y_train = x_all[55000:], y_all[55000:], x_all[:55000], y_all[:55000]

# %% [markdown]
# ## 1. 교사와 학생
#
# 교사는 채널이 넉넉한 CNN, 학생은 채널을 크게 줄인 같은 구조의 CNN이다.

# %%
def cnn(c1, c2, h):
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, 1, 1), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, 1, 1), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c2, c2, 3, 1, 1), nn.BatchNorm2d(c2), nn.ReLU(), nn.AdaptiveAvgPool2d(3),
        nn.Flatten(), nn.Linear(9 * c2, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 10)).to(device)


def augment(x):
    """2픽셀 이동 + 좌우 뒤집기"""
    dx, dy = torch.randint(-2, 3, (2,)).tolist()
    x = torch.roll(x, (dy, dx), (2, 3))
    return torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(b) for b in x.split(1000)])


accuracy = lambda model, x, y: (predict(model, x).argmax(1) == y).float().mean().item()
count = lambda m: sum(p.numel() for p in m.parameters())


def fit(model, x, y, epochs, teacher=None, tau=4.0, a=0.7, lr=3e-3, B=128, seed=0):
    """teacher가 있으면 지식 증류: a · 부드러운 정답 + (1 - a) · 실제 정답"""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * -(-len(x) // B))
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(x), device=device).split(B):
            xb = augment(x[idx])
            z = model(xb)
            loss = F.cross_entropy(z, y[idx])
            if teacher is not None:
                with torch.no_grad():
                    soft = F.softmax(teacher(xb) / tau, 1)
                kd = F.kl_div(F.log_softmax(z / tau, 1), soft, reduction="batchmean") * tau ** 2
                loss = a * kd + (1 - a) * loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return time.perf_counter() - t0


torch.manual_seed(0)
teacher = cnn(32, 96, 128)
sec = fit(teacher, x_train, y_train, epochs=8)
teacher.eval()
print(f"교사: 파라미터 {count(teacher):,}개  검증 정확도 {accuracy(teacher, x_val, y_val):.4f}  ({sec:.0f}초)")

# %% [markdown]
# **부드러운 정답.** 교사의 확률에는 "이 셔츠는 티셔츠와도 닮았다"는 정보가 들어 있다. 온도 $\tau$로 나누면 그 정보가 더 잘 보인다.

# %%
i = (y_val == 6).nonzero()[2, 0]
z = predict(teacher, x_val[i:i + 1])[0]
for tau in (1.0, 4.0):
    p = F.softmax(z / tau, 0)
    print(f"τ = {tau}: ", "  ".join(f"{CLASSES[k]} {p[k]:.3f}" for k in p.argsort(descending=True)[:4].tolist()))

# %% [markdown]
# ## 2. 지식 증류
#
# 네 가지를 비교한다. 레이블이 적은 상황도 보려고 학습 이미지 55,000장과 2,000장에서 각각 잰다. 시드 세 개의 평균이다.
#
# - **정답만**: 보통의 학습.
# - **증류 τ = 1, τ = 4**: 교사의 확률 70%, 실제 정답 30%. 온도가 높을수록 작은 확률까지 맞히게 한다.
# - **교사의 예측만**: 55,000장에 실제 정답을 쓰지 않는다($a = 1$). 레이블 없는 이미지가 많고 교사가 있을 때의 상황이다.

# %%
students = {}
for n, ep, plans in ((2000, 40, ("정답만", "증류 τ=1", "증류 τ=4")), (55000, 4, ("정답만", "증류 τ=1", "증류 τ=4", "교사의 예측만"))):
    for name in plans:
        opt = {"정답만": {}, "증류 τ=1": dict(teacher=teacher, tau=1.0), "증류 τ=4": dict(teacher=teacher, tau=4.0),
               "교사의 예측만": dict(teacher=teacher, tau=1.0, a=1.0)}[name]
        accs = []
        for seed in range(3):
            torch.manual_seed(seed)
            s = cnn(8, 16, 32)
            fit(s, x_train[:n], y_train[:n], epochs=ep, seed=seed, **opt)
            accs.append(accuracy(s, x_val, y_val))
        students[(n, name)] = s
        print(f"학습 {n:6,}장  {name:8s}  검증 정확도 {np.mean(accs):.4f}  (시드별 {', '.join(f'{a:.4f}' for a in accs)})")
student = students[(55000, "증류 τ=1")]
print(f"학생: 파라미터 {count(student):,}개 (교사의 1/{count(teacher) / count(student):.0f})")

# %% [markdown]
# ## 3. int8 양자화
#
# 가중치 텐서를 8비트 정수로 바꾼다. 대칭 양자화는 $q = \mathrm{round}(w / s)$, $s = \max|w| / 127$이고 되돌리면 $\hat w = s\,q$다. 층 전체에 배율 하나를 쓰는 방법(텐서별)과 출력 채널마다 따로 쓰는 방법(채널별)을 비교하고, 비트 수를 8에서 2까지 줄여 본다. 계산은 되돌린 값으로 하므로(가짜 양자화) 정확도의 변화만 잰다.

# %%
def quantize(w, bits=8, per_channel=True):
    qmax = 2 ** (bits - 1) - 1
    m = w.abs().flatten(1).amax(1).view(-1, *[1] * (w.dim() - 1)) if per_channel else w.abs().max()
    s = (m / qmax).clamp(min=1e-12)
    return torch.round(w / s).clamp(-qmax, qmax), s


def quantized_copy(model, bits, per_channel):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for layer in m:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                q, s = quantize(layer.weight, bits, per_channel)
                layer.weight.copy_(q * s)
    return m


for name, m in (("교사", teacher), ("학생", student)):
    print(f"{name}: 원본 {accuracy(m, x_val, y_val):.4f}")
    for bits in (8, 6, 4, 3, 2):
        a, b = (accuracy(quantized_copy(m, bits, pc), x_val, y_val) for pc in (False, True))
        print(f"  {bits}비트: 텐서별 {a:.4f}  채널별 {b:.4f}")
w = teacher[4].weight
q, s = quantize(w)
print(f"\n둘째 합성곱의 int8 오차: 최대 {(q * s - w).abs().max():.5f},  이론상 최대(배율의 절반) {s.max() / 2:.5f}")


def size_kb(state):
    f = io.BytesIO()
    torch.save(state, f)
    return len(f.getvalue()) / 1024


int8_state = {}
for k, v in student.state_dict().items():
    if v.dim() >= 2:
        q, s = quantize(v)
        int8_state[k], int8_state[k + ".scale"] = q.to(torch.int8).cpu(), s.flatten().cpu()
    else:
        int8_state[k] = v.cpu()
print(f"파일 크기: 교사 float32 {size_kb(teacher.state_dict()):.0f} KB,  학생 float32 {size_kb(student.state_dict()):.0f} KB,  학생 int8 {size_kb(int8_state):.0f} KB")

# %% [markdown]
# ## 4. ONNX로 내보내기
#
# ONNX는 모델의 계산 그래프를 담는 공통 형식이다. 내보낸 파일은 PyTorch가 없는 서버, 휴대폰, 브라우저에서도 실행된다. 내보낸 뒤에는 반드시 원래 모델과 출력이 같은지 확인한다.

# %%
import onnxruntime as ort

deploy = copy.deepcopy(student).cpu().eval()
batch = torch.export.Dim("batch", min=1, max=4096)
torch.onnx.export(deploy, (x_test[:2].cpu(),), "student.onnx", input_names=["image"], output_names=["logits"],
                  dynamic_shapes=({0: batch},), dynamo=True, external_data=False, verbose=False)
sess = ort.InferenceSession("student.onnx", providers=["CPUExecutionProvider"])
xt = x_test.cpu()
with torch.no_grad():
    a = deploy(xt[:1000]).numpy()
b = sess.run(None, {"image": xt[:1000].numpy()})[0]
print(f"파일 {os.path.getsize('student.onnx') / 1024:.0f} KB,  PyTorch와 출력의 최대 차이 {np.abs(a - b).max():.1e}")
pred = np.concatenate([sess.run(None, {"image": xt[i:i + 1000].numpy()})[0].argmax(1) for i in range(0, 10000, 1000)])
print(f"ONNX Runtime 테스트 정확도 {(pred == y_test.cpu().numpy()).mean():.4f}")


def latency(f, n=300):
    f()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return 1000 * np.percentile(ts, [50, 95])


one = xt[:1]
teacher_cpu = copy.deepcopy(teacher).cpu().eval()
with torch.no_grad():
    for name, f in [("교사 PyTorch", lambda: teacher_cpu(one)), ("학생 PyTorch", lambda: deploy(one)),
                    ("학생 ONNX Runtime", lambda: sess.run(None, {"image": one.numpy()}))]:
        p50, p95 = latency(f)
        print(f"{name:18s} 이미지 1장 CPU 지연 시간: 중앙값 {p50:.2f} ms, 95% {p95:.2f} ms")

# %% [markdown]
# ## 5. 최종 비교
#
# 검증 세트로 모든 선택을 마친 뒤 테스트 정확도를 한 번 잰다.

# %%
for name, m in (("교사", teacher), ("학생 (증류)", student), ("학생 (증류 + int8)", quantized_copy(student, 8, True))):
    print(f"{name:18s} 파라미터 {count(m):8,}개  테스트 정확도 {accuracy(m, x_test, y_test):.4f}")

# %% [markdown]
# ## 6. Gradio 데모
#
# 이미지를 올리면 예측 확률을 보여 주는 웹 화면이다. 학습할 때와 **똑같은 전처리**를 해야 한다. Fashion-MNIST는 검은 바탕에 밝은 옷이므로, 흰 바탕의 사진은 밝기를 뒤집는다. `demo.launch(share=True)`를 실행하면 72시간 동안 유효한 공개 주소가 나온다.

# %%
def classify(image):
    """PIL 이미지 → 클래스별 확률"""
    g = np.asarray(image.convert("L").resize((28, 28)), dtype=np.float32) / 255
    if g[[0, -1], :].mean() > 0.5:                             # 가장자리가 밝으면 흰 바탕으로 본다
        g = 1 - g
    x = ((g - 0.2860) / 0.3530)[None, None]
    z = sess.run(None, {"image": x})[0][0]
    p = np.exp(z - z.max())
    return {c: float(v) for c, v in zip(CLASSES, p / p.sum())}


from PIL import Image

img = Image.fromarray(test_set.data[0].numpy())
r = classify(img)
print("정답", CLASSES[test_set.targets[0]], " 예측", sorted(r.items(), key=lambda kv: -kv[1])[:2])
r2 = classify(Image.fromarray(255 - test_set.data[0].numpy()))
print("밝기를 뒤집은 사진도 같은 결과인가:", max(r, key=r.get) == max(r2, key=r2.get))

# %%
import gradio as gr

demo = gr.Interface(classify, gr.Image(type="pil", label="옷 사진"), gr.Label(num_top_classes=3, label="예측"),
                    title="의류 분류기", description="Fashion-MNIST로 학습한 작은 CNN. 단색 배경의 옷 한 벌 사진을 올린다.")
# demo.launch(share=True)                                      # 주석을 지우면 공개 주소가 생긴다
print("데모 준비 완료:", type(demo).__name__)

# %% [markdown]
# ## 7. 연습
#
# 1. 학생의 크기를 `cnn(16, 32, 64)`로 키우고 온도 1과 4를 다시 비교하라. 학생이 커지면 높은 온도의 손해가 줄어드는가?
# 2. 활성값도 양자화하라. 검증 이미지 500장으로 층마다 출력의 범위를 재고, 순전파 훅으로 출력을 8비트로 반올림한 뒤 정확도를 잰다.
# 3. 휴대폰으로 찍은 옷 사진 10장을 데모에 넣어 보고, 테스트 정확도와 실제 사용의 차이를 분석하라(분포 이동).
