import sys
from pathlib import Path
import torch
import torch.nn as nn
from snntorch import functional as SF

# 프로젝트 루트 경로 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from config import GTSRB_MODEL_WEIGHTS_DIR
from dataset.gtsrb_dataset import get_gtsrb_kfold_loaders
from model.gtsrb_spiking_net import GTSRBSpikingNet

# ── 하이퍼파라미터 설정 ────────────────────────────────────────────────────────
BATCH_SIZE    = 128
NUM_EPOCHS    = 30
NUM_STEPS     = 4       # User config: timesteps=4
LEARNING_RATE = 1e-3
BETA          = 1.0     # User config: beta=1.0
KFOLD         = 5       # User config: kfold=5


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_single_fold(fold_idx: int, device: torch.device):
    print(f"\n============================================================")
    print(f" [Fold {fold_idx + 1}/{KFOLD}] 학습 시작")
    print(f"============================================================")
    
    # 1. 데이터 로더 준비
    train_loader, val_loader, test_loader = get_gtsrb_kfold_loaders(
        kfold_index=fold_idx,
        batch_size=BATCH_SIZE,
        kfold=KFOLD
    )
    
    # 2. SNN 모델 선언
    net = GTSRBSpikingNet(beta=BETA).to(device)
    
    # 3. 옵티마이저, 스케줄러, 손실 함수 정의
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    loss_fn = SF.ce_rate_loss()  # 정적 이미지 처리에 효과적인 Cross Entropy Rate Loss
    
    best_val_acc = 0.0
    best_model_path = GTSRB_MODEL_WEIGHTS_DIR / f"best_gtsrb_snn_fold{fold_idx}.pth"
    
    for epoch in range(NUM_EPOCHS):
        # ─── Training ───
        net.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
            data = data.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            spk_rec, _ = net(data, num_steps=NUM_STEPS)
            
            loss = loss_fn(spk_rec, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = spk_rec.sum(dim=0).max(1)
            train_correct += (predicted == targets).sum().item()
            train_total += targets.size(0)
            
        train_acc = 100.0 * train_correct / train_total
        train_loss /= len(train_loader)
        
        # ─── Validation ───
        net.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data = data.to(device)
                targets = targets.to(device)
                
                spk_rec, _ = net(data, num_steps=NUM_STEPS)
                loss = loss_fn(spk_rec, targets)
                
                val_loss += loss.item()
                _, predicted = spk_rec.sum(dim=0).max(1)
                val_correct += (predicted == targets).sum().item()
                val_total += targets.size(0)
                
        val_acc = 100.0 * val_correct / val_total
        val_loss /= len(val_loader)
        
        print(f"Epoch [{epoch+1:>2}/{NUM_EPOCHS}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")
              
        scheduler.step()
        
        # 최고 검증 성능 가중치 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(net.state_dict(), best_model_path)
            print(f"  → Best model saved for Fold {fold_idx + 1} (Val Acc: {best_val_acc:.2f}%)")
            
    # ─── Test Evaluation using Best Weights of this Fold ───
    print(f"\n[Fold {fold_idx + 1}] 검증 완료. 최고 가중치 로드 및 테스트 데이터셋 평가...")
    net.load_state_dict(torch.load(best_model_path))
    net.eval()
    
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device)
            spk_rec, _ = net(data, num_steps=NUM_STEPS)
            _, predicted = spk_rec.sum(dim=0).max(1)
            test_correct += (predicted == targets).sum().item()
            test_total += targets.size(0)
            
    test_acc = 100.0 * test_correct / test_total
    print(f"Fold {fold_idx + 1} 결과: Best Val Acc = {best_val_acc:.2f}% | Test Acc = {test_acc:.2f}%")
    
    return best_val_acc, test_acc


def main():
    device = select_device()
    print(f"Device: {device}")
    
    GTSRB_MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    
    fold_val_accuracies = []
    fold_test_accuracies = []
    
    for fold in range(KFOLD):
        val_acc, test_acc = train_single_fold(fold, device)
        fold_val_accuracies.append(val_acc)
        fold_test_accuracies.append(test_acc)
        
    print(f"\n{'='*60}")
    print(f" K-Fold 교차 검증 최종 결과 요약")
    print(f"{'='*60}")
    for fold in range(KFOLD):
        print(f" Fold {fold + 1} | Val Acc: {fold_val_accuracies[fold]:.2f}% | Test Acc: {fold_test_accuracies[fold]:.2f}%")
    print("-" * 60)
    print(f" 평균 Validation Accuracy: {sum(fold_val_accuracies)/KFOLD:.2f}%")
    print(f" 평균 Test Accuracy:       {sum(fold_test_accuracies)/KFOLD:.2f}%")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
