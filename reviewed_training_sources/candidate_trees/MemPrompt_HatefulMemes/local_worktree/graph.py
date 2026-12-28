import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 1. image_d41e67.png 표 데이터 정형화 구축
data = [
    # [Group 1] Train: Img 100% / Txt 30%
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg100%/Txt30%", "Model": "Mem", "AUROC": 57.02},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg100%/Txt30%", "Model": "MAP", "AUROC": 56.17},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg100%/Txt30%", "Model": "ViLT", "AUROC": 60.48},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg30%/Txt100%", "Model": "Mem", "AUROC": 58.16},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg30%/Txt100%", "Model": "MAP", "AUROC": 60.23},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg30%/Txt100%", "Model": "ViLT", "AUROC": 59.05},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg65%/Txt65%", "Model": "Mem", "AUROC": 56.80},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg65%/Txt65%", "Model": "MAP", "AUROC": 58.25},
    {"Train": "Train: Img 100% / Txt 30%", "Test": "Test:\nImg65%/Txt65%", "Model": "ViLT", "AUROC": 60.21},

    # [Group 2] Train: Img 30% / Txt 100%
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg100%/Txt30%", "Model": "Mem", "AUROC": 59.87},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg100%/Txt30%", "Model": "MAP", "AUROC": 54.31},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg100%/Txt30%", "Model": "ViLT", "AUROC": 59.38},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg30%/Txt100%", "Model": "Mem", "AUROC": 65.48},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg30%/Txt100%", "Model": "MAP", "AUROC": 62.37},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg30%/Txt100%", "Model": "ViLT", "AUROC": 61.63},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg65%/Txt65%", "Model": "Mem", "AUROC": 62.52},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg65%/Txt65%", "Model": "MAP", "AUROC": 57.87},
    {"Train": "Train: Img 30% / Txt 100%", "Test": "Test:\nImg65%/Txt65%", "Model": "ViLT", "AUROC": 61.87},

    # [Group 3] Train: Img 65% / Txt 65%
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg100%/Txt30%", "Model": "Mem", "AUROC": 58.20},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg100%/Txt30%", "Model": "MAP", "AUROC": 55.43},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg100%/Txt30%", "Model": "ViLT", "AUROC": 60.18},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg30%/Txt100%", "Model": "Mem", "AUROC": 62.04},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg30%/Txt100%", "Model": "MAP", "AUROC": 60.08},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg30%/Txt100%", "Model": "ViLT", "AUROC": 61.55},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg65%/Txt65%", "Model": "Mem", "AUROC": 61.12},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg65%/Txt65%", "Model": "MAP", "AUROC": 57.25},
    {"Train": "Train: Img 65% / Txt 65%", "Test": "Test:\nImg65%/Txt65%", "Model": "ViLT", "AUROC": 61.68},
]

df = pd.DataFrame(data)

# 2. 스타일 및 서브플롯 캔버스 생성 (1행 3열 구조)
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
train_settings = df["Train"].unique()

# 고급 아카데믹 3색 팔레트 세팅 (MemPrompt: 블루, MAP: 오렌지, ViLT: 그린)
custom_palette = {"Mem": "#4C72B0", "MAP": "#DD8452", "ViLT": "#55A868"}

# 3. 각 훈련 그룹별 그래프 드로잉 루프
for i, train_set in enumerate(train_settings):
    sub_df = df[df["Train"] == train_set]
    ax = axes[i]
    
    # 그룹 막대그래프 생성
    barplot = sns.barplot(
        data=sub_df,
        x="Test",
        y="AUROC",
        hue="Model",
        palette=custom_palette,
        ax=ax,
        edgecolor="black",
        linewidth=0.7
    )
    
    # 그래프 세부 디테일 빌드
    ax.set_title(train_set, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("", fontsize=10)
    ax.set_ylabel("AUROC (%)" if i == 0 else "", fontsize=12, fontweight="bold")
    ax.set_ylim(50, 68) # 차이를 명확하게 도출하기 위한 Y축 압축 구간 설정
    
    # 범례 제어 (첫 번째 서브플롯에만 대표로 표시)
    if i == 0:
        ax.legend(title="Models", title_fontsize='11', loc='upper left', frameon=True)
    else:
        ax.get_legend().remove()
        
    # 막대 상단에 점수 텍스트(Annotation) 주입 코드
    for p in barplot.patches:
        if p.get_height() > 0: # 0값 예외 처리
            ax.annotate(
                f"{p.get_height():.2f}",
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center',
                va='center',
                xytext=(0, 8),
                textcoords='offset points',
                fontsize=9,
                fontweight='bold',
                color='black'
            )

# 4. 전체 레이아웃 다듬기 및 파일 저장
plt.suptitle("Hateful Memes Multimodal Robustness Evaluation (70% Missing Rate)", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()

# 이미지 파일로 즉시 고해상도 출력 저장 (논문 투고 규격 300 DPI)
plt.savefig("hateful_memes_robustness_results.png", dpi=300, bbox_inches="tight")
plt.show()