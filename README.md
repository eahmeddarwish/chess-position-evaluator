# ♟ Chess Position Evaluator (V7 HULK)

**SE-ResNet-20 dual-head neural network for chess position evaluation and move prediction.**
**شبكة عصبية SE-ResNet-20 بترويسة مزدوجة لتقييم مواقع الشطرنج والتنبؤ بأفضل النقلات.**

By **Ahmed Darwish** – Python • Arduino • Raspberry Pi • AI/ML

---

## English

### Overview
This model evaluates any chess position (given as a FEN string) and outputs:
- A **value** in [-1, 1] estimating how favorable the position is for White.
- A **policy** over 20,480 possible moves (including underpromotions), used to rank legal moves by predicted quality.

It uses a dual-head SE-ResNet-20 architecture (Squeeze-and-Excitation residual blocks), inspired by AlphaZero-style value/policy networks, trained on millions of real chess positions and master-level games.

### Architecture
| Property | Value |
|---|---|
| Architecture | SE-ResNet-20, Dual Head |
| Parameters | 47,450,753 |
| Input | 18 x 8 x 8 (board planes) |
| Value head | tanh, range [-1, 1] |
| Policy head | 20,480 logits |
| Best validation loss | 0.0302 |

### Training Data
- Kaggle Chess Evaluations dataset — 12.9M labeled positions
- Lichess games (October 2023) — 2M+ moves from players rated 2000+ ELO

### Tech Stack
Python, PyTorch, python-chess, NumPy, Hugging Face Hub

### Model Weights
https://huggingface.co/engdarwish/chess-position-evaluator

### Quick Start
```bash
pip install torch python-chess huggingface_hub numpy
git clone https://github.com/eahmeddarwish/chess-position-evaluator.git
cd chess-position-evaluator
python inference.py
```

### Files
| File | Description |
|---|---|
| `inference.py` | Full architecture + ready-to-run inference example |
| `config.json` | Model configuration and metadata |

---

## العربية

### نظرة عامة
يقوم هذا النموذج بتقييم أي موقف شطرنج (بصيغة FEN) وينتج:
- **قيمة تقييم** بين -1 و 1 تقيس مدى أفضلية الموقف لصالح اللاعب الأبيض.
- **سياسة حركات** على 20,480 نقلة محتملة (بما فيها الترقيات الفرعية) لترتيب أفضل النقلات الممكنة.

يستخدم النموذج معمارية SE-ResNet-20 بترويسة مزدوجة (Squeeze-and-Excitation)، مستلهمة من شبكات AlphaZero، وتم تدريبه على ملايين المواقف ومباريات اللاعبين المحترفين.

### البنية التقنية
- المعمارية: SE-ResNet-20 بترويسة مزدوجة
- عدد المعاملات: 47,450,753
- أفضل خسارة تحقق: 0.0302

### بيانات التدريب
- مجموعة Kaggle Chess Evaluations — 12.9 مليون موقف مصنف
- مباريات Lichess (أكتوبر 2023) — أكثر من 2 مليون نقلة من لاعبين تفوق تصنيفهم 2000 ELO

### التشغيل محليًا
```bash
pip install torch python-chess huggingface_hub numpy
git clone https://github.com/eahmeddarwish/chess-position-evaluator.git
cd chess-position-evaluator
python inference.py
```

### نموذج جاهز
https://huggingface.co/engdarwish/chess-position-evaluator

---

## Author • المطور
**Ahmed Darwish**
- GitHub: [@eahmeddarwish](https://github.com/eahmeddarwish)
- Hugging Face: [@engdarwish](https://huggingface.co/engdarwish)
- Email: eahmeddarwish@gmail.com

## License
MIT
