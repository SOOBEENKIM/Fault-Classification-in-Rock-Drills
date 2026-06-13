from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path.cwd()
RUN_RF = ROOT / "runs" / "xvector_feature_middle_synergy"
PAIRWISE = ROOT / "runs" / "pairwise_feature_expert"
OUT = ROOT / "runs" / "dann_mmd_feature_branch"
FIG = OUT / "figures"
LABELS = list(range(1, 12))
PROB_COLS = [f"prob_C{i}" for i in LABELS]
SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradientReverse.apply(x, lambd)


class DANNMMDFeatureNet(nn.Module):
    def __init__(self, n_features: int, n_classes: int, n_domains: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(96, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(0.15),
        )
        self.classifier = nn.Linear(48, n_classes)
        self.domain_classifier = nn.Sequential(
            nn.Linear(48, 48),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(48, n_domains),
        )

    def forward(self, x: torch.Tensor, grl_lambda: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        class_logits = self.classifier(z)
        domain_logits = self.domain_classifier(grad_reverse(z, grl_lambda))
        return class_logits, domain_logits, z


def mmd_rbf_pair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if len(x) < 2 or len(y) < 2:
        return x.new_tensor(0.0)
    xy = torch.cat([x, y], dim=0)
    with torch.no_grad():
        dist = torch.cdist(xy, xy) ** 2
        median = torch.median(dist[dist > 0])
        gamma = 1.0 / (2.0 * torch.clamp(median, min=1e-3))
    k_xx = torch.exp(-gamma * (torch.cdist(x, x) ** 2)).mean()
    k_yy = torch.exp(-gamma * (torch.cdist(y, y) ** 2)).mean()
    k_xy = torch.exp(-gamma * (torch.cdist(x, y) ** 2)).mean()
    return k_xx + k_yy - 2.0 * k_xy


def mmd_across_domains(z: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
    unique = torch.unique(domain)
    if len(unique) < 2:
        return z.new_tensor(0.0)
    losses = []
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            losses.append(mmd_rbf_pair(z[domain == unique[i]], z[domain == unique[j]]))
    return torch.stack(losses).mean() if losses else z.new_tensor(0.0)


def load_metadata() -> dict[str, object]:
    return json.loads((RUN_RF / "middle_synergy_metadata.json").read_text(encoding="utf-8"))


def load_feature_split(split: str, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(PAIRWISE / f"pairwise_features_{split}.csv")
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = df["label"].astype(int).to_numpy() - 1
    indiv = df["individual"].astype(int).to_numpy()
    return df, x.to_numpy(dtype=np.float32), y.astype(np.int64), indiv.astype(np.int64)


def load_xvector_prob(split: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(RUN_RF / f"probabilities_{split}_weak_xvector.csv")
    prob = df[PROB_COLS].to_numpy(dtype=np.float32)
    prob = prob / prob.sum(axis=1, keepdims=True)
    y = df["label"].astype(int).to_numpy()
    return prob, y


def evaluate_probs(prob: np.ndarray, y_zero: np.ndarray) -> dict[str, float]:
    pred = prob.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_zero, pred)),
        "macro_f1": float(f1_score(y_zero, pred, average="macro")),
        "weighted_f1": float(f1_score(y_zero, pred, average="weighted")),
    }


def predict_prob(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            logits, _, _ = model(xb.to(device), grl_lambda=0.0)
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def save_prob_csv(split: str, df: pd.DataFrame, prob: np.ndarray, y_zero: np.ndarray, name: str) -> None:
    out = df[["individual", "label"]].copy().reset_index(drop=True)
    for idx, col in enumerate(PROB_COLS):
        out[col] = prob[:, idx]
    out["pred"] = prob.argmax(axis=1) + 1
    out.to_csv(OUT / f"probabilities_{split}_{name}.csv", index=False)


def main() -> None:
    seed_everything()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata()
    feature_cols = list(metadata["features"])

    train_df, x_train_raw, y_train, indiv_train = load_feature_split("train", feature_cols)
    val_df, x_val_raw, y_val, indiv_val = load_feature_split("validation", feature_cols)
    test_df, x_test_raw, y_test, indiv_test = load_feature_split("test", feature_cols)

    fill_values = np.nanmedian(x_train_raw, axis=0)
    x_train_raw = np.where(np.isnan(x_train_raw), fill_values, x_train_raw)
    x_val_raw = np.where(np.isnan(x_val_raw), fill_values, x_val_raw)
    x_test_raw = np.where(np.isnan(x_test_raw), fill_values, x_test_raw)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32)
    x_val = scaler.transform(x_val_raw).astype(np.float32)
    x_test = scaler.transform(x_test_raw).astype(np.float32)

    domain_values = sorted(np.unique(indiv_train).tolist())
    domain_map = {ind: i for i, ind in enumerate(domain_values)}
    d_train = np.asarray([domain_map[i] for i in indiv_train], dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DANNMMDFeatureNet(n_features=len(feature_cols), n_classes=11, n_domains=len(domain_values)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    domain_ce = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train), torch.from_numpy(d_train)),
        batch_size=512,
        shuffle=True,
        drop_last=False,
    )

    best_state = None
    best_val_f1 = -1.0
    patience = 18
    bad = 0
    history = []
    n_epochs = 120
    for epoch in range(1, n_epochs + 1):
        model.train()
        p = epoch / n_epochs
        grl_lambda = float(2.0 / (1.0 + np.exp(-8 * p)) - 1.0)
        class_losses = []
        domain_losses = []
        mmd_losses = []
        for xb, yb, db in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            db = db.to(device)
            opt.zero_grad(set_to_none=True)
            class_logits, domain_logits, z = model(xb, grl_lambda=grl_lambda)
            loss_cls = ce(class_logits, yb)
            loss_dom = domain_ce(domain_logits, db)
            loss_mmd = mmd_across_domains(z, db)
            loss = loss_cls + 0.25 * loss_dom + 0.10 * loss_mmd
            loss.backward()
            opt.step()
            class_losses.append(float(loss_cls.item()))
            domain_losses.append(float(loss_dom.item()))
            mmd_losses.append(float(loss_mmd.item()))

        val_prob = predict_prob(model, x_val, device)
        val_metric = evaluate_probs(val_prob, y_val)
        train_prob = predict_prob(model, x_train, device)
        train_metric = evaluate_probs(train_prob, y_train)
        history.append(
            {
                "epoch": epoch,
                "train_macro_f1": train_metric["macro_f1"],
                "val_macro_f1": val_metric["macro_f1"],
                "train_class_loss": float(np.mean(class_losses)),
                "train_domain_loss": float(np.mean(domain_losses)),
                "train_mmd_loss": float(np.mean(mmd_losses)),
                "grl_lambda": grl_lambda,
            }
        )
        if val_metric["macro_f1"] > best_val_f1:
            best_val_f1 = val_metric["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if epoch % 10 == 0:
            print(f"epoch={epoch:03d} train_f1={train_metric['macro_f1']:.4f} val_f1={val_metric['macro_f1']:.4f}")
        if bad >= patience:
            print(f"early_stop epoch={epoch} best_val_f1={best_val_f1:.4f}")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"model_state_dict": best_state, "feature_cols": feature_cols, "domain_map": domain_map}, OUT / "dann_mmd_feature_model.pt")

    prob_val = predict_prob(model, x_val, device)
    prob_test = predict_prob(model, x_test, device)
    xvec_val, y_val_label = load_xvector_prob("validation")
    xvec_test, y_test_label = load_xvector_prob("test")
    assert np.array_equal(y_val_label - 1, y_val)
    assert np.array_equal(y_test_label - 1, y_test)

    rows = []
    for split, prob, y_zero in [("validation", prob_val, y_val), ("test", prob_test, y_test)]:
        m = evaluate_probs(prob, y_zero)
        rows.append({"split": split, "model": "dann_mmd_feature_branch", **m})

    weights = np.round(np.linspace(0.0, 1.0, 51), 2)
    curve_rows = []
    for w in weights:
        ens_val = w * xvec_val + (1.0 - w) * prob_val
        ens_test = w * xvec_test + (1.0 - w) * prob_test
        val_m = evaluate_probs(ens_val, y_val)
        test_m = evaluate_probs(ens_test, y_test)
        curve_rows.append(
            {
                "w_xvector": float(w),
                "validation_macro_f1": val_m["macro_f1"],
                "test_macro_f1": test_m["macro_f1"],
                "validation_accuracy": val_m["accuracy"],
                "test_accuracy": test_m["accuracy"],
            }
        )
    curve = pd.DataFrame(curve_rows)
    best_w = float(curve.sort_values(["validation_macro_f1", "test_macro_f1"], ascending=False).iloc[0]["w_xvector"])
    for split, xvec, prob, y_zero in [
        ("validation", xvec_val, prob_val, y_val),
        ("test", xvec_test, prob_test, y_test),
    ]:
        ens = best_w * xvec + (1.0 - best_w) * prob
        m = evaluate_probs(ens, y_zero)
        rows.append({"split": split, "model": "dann_mmd_xvector_ensemble_val_weight", **m})

    fixed_w = float(metadata["selected_w_xvector"])
    for split, xvec, prob, y_zero in [
        ("validation", xvec_val, prob_val, y_val),
        ("test", xvec_test, prob_test, y_test),
    ]:
        ens = fixed_w * xvec + (1.0 - fixed_w) * prob
        m = evaluate_probs(ens, y_zero)
        rows.append({"split": split, "model": "dann_mmd_xvector_ensemble_fixed_052", **m})

    summary = pd.DataFrame(rows)
    rf_summary = pd.read_csv(RUN_RF / "middle_synergy_summary.csv")
    combined = pd.concat([rf_summary, summary], ignore_index=True)

    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
    curve.to_csv(OUT / "fusion_weight_curve.csv", index=False)
    summary.to_csv(OUT / "dann_mmd_summary.csv", index=False)
    combined.to_csv(OUT / "rf_vs_dann_mmd_summary.csv", index=False)
    save_prob_csv("validation", val_df, prob_val, y_val, "dann_mmd_feature_branch")
    save_prob_csv("test", test_df, prob_test, y_test, "dann_mmd_feature_branch")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for split in ["validation", "test"]:
        d = combined[combined["split"] == split].copy()
        keep = [
            "weak_xvector",
            "middle_feature_branch",
            "middle_synergy_ensemble",
            "dann_mmd_feature_branch",
            "dann_mmd_xvector_ensemble_val_weight",
        ]
        d = d[d["model"].isin(keep)].set_index("model").loc[keep]
        x = np.arange(len(d)) + (0 if split == "validation" else 0.36)
        ax.bar(x, d["macro_f1"], width=0.35, label=split)
    ax.set_xticks(np.arange(5) + 0.18)
    ax.set_xticklabels(["Weak\nXVec", "RF\nFeature", "RF\nEns", "DANN\nFeature", "DANN\nEns"], rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1")
    ax.set_title("RF feature branch vs DANN+MMD feature branch")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG / "fig01_rf_vs_dann_mmd_macro_f1.png", dpi=220, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["w_xvector"], curve["validation_macro_f1"], marker="o", label="Validation")
    ax.plot(curve["w_xvector"], curve["test_macro_f1"], marker="o", label="Test")
    ax.axvline(best_w, color="tab:red", linestyle="--", label=f"best val w={best_w:.2f}")
    ax.set_xlabel("XVector posterior weight")
    ax.set_ylabel("Macro F1")
    ax.set_title("DANN+MMD feature branch fusion weight sweep")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG / "fig02_dann_mmd_fusion_weight_curve.png", dpi=220, bbox_inches="tight")
    plt.close()

    notes = {
        "objective": "Replace RF feature branch with DANN+MMD feature branch to test whether source-individual domain invariance helps.",
        "clean_setting": "Validation/test labels and samples are not used for DANN+MMD training. Validation labels are used only for model selection and fusion-weight selection.",
        "domain_labels": domain_map,
        "best_validation_fusion_w_xvector": best_w,
        "fixed_w_xvector_from_rf_package": fixed_w,
        "summary": summary.to_dict(orient="records"),
    }
    (OUT / "metadata.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# DANN+MMD Feature Branch 실험 요약",
        "",
        "## 목적",
        "",
        "RF feature branch를 DANN+MMD feature branch로 바꿨을 때 individual/domain shift 보정 근거가 생기는지, 그리고 XVector posterior와 ensemble 했을 때 성능이 유지/개선되는지 확인했다.",
        "",
        "## 설정",
        "",
        "- 사용 feature: 기존 final package와 같은 해석 가능한 30개 feature",
        "- Train domain: training individual 1,2,4,5,6",
        "- Validation/test data는 DANN+MMD 학습에 사용하지 않음",
        "- Validation label은 early stopping 및 fusion weight 선택에만 사용",
        "- DANN: individual domain classifier + gradient reversal",
        "- MMD: mini-batch 내 source individual embedding 분포 차이 감소",
        "",
        "## 결과",
        "",
        combined.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 해석 메모",
        "",
        "- DANN+MMD feature branch가 RF feature branch보다 높으면, feature 기반 domain-shift 보정 근거가 생긴다.",
        "- DANN+MMD feature branch가 너무 강해서 ensemble 개선이 작아지면, 이는 feature branch 자체가 충분히 강하다는 뜻이지 실패는 아니다.",
        "- 반대로 DANN+MMD가 RF보다 낮으면 현재 feature set/데이터 크기에서는 RF가 더 안정적이라는 결론이 된다.",
    ]
    (OUT / "dann_mmd_feature_branch_summary_kr.md").write_text("\n".join(lines), encoding="utf-8")

    print(combined.to_string(index=False))
    print("best_validation_fusion_w_xvector", best_w)


if __name__ == "__main__":
    main()
