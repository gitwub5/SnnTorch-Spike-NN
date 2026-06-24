import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, ConcatDataset, random_split
from config import GTSRB_DATA_DIR

def get_gtsrb_kfold_loaders(kfold_index: int, batch_size: int = 128, kfold: int = 5):
    """
    GTSRB 데이터셋을 로드하고, k-fold 교차 검증을 위한 데이터 로더를 반환합니다.
    전처리 과정은 npx_data_manager.py와 동일하게 구성됩니다.
    
    Args:
        kfold_index: 검증용으로 사용할 fold의 인덱스 (0 ~ kfold-1)
        batch_size: 학습 배치 크기
        kfold: 분할할 fold의 수
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    # npx_data_manager.py 와 동일한 전처리 파이프라인
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0, 0, 0), (1, 1, 1))
    ])
    
    # GTSRB 데이터셋 로드 (데이터 디렉토리가 없으면 자동 다운로드)
    dataset_train_and_val = datasets.GTSRB(root=str(GTSRB_DATA_DIR), split='train', download=True, transform=transform)
    dataset_test = datasets.GTSRB(root=str(GTSRB_DATA_DIR), split='test', download=True, transform=transform)
    
    # npx_data_manager.py의 분할 로직 재현
    total_len = len(dataset_train_and_val)
    chunk_size = total_len // kfold
    chunk_size_list = [chunk_size] * (kfold - 1)
    chunk_size_list.append(total_len - chunk_size * (kfold - 1))
    
    # 분할의 일관성을 위해 고정된 시드 설정
    generator = torch.Generator().manual_seed(42)
    dataset_both_list = random_split(dataset_train_and_val, chunk_size_list, generator=generator)
    
    # 검증셋 선택 및 나머지 fold들을 학습 데이터로 병합
    dataset_val = dataset_both_list[kfold_index]
    dataset_train_subset_list = dataset_both_list[:kfold_index] + dataset_both_list[kfold_index+1:]
    dataset_train = ConcatDataset(dataset_train_subset_list)
    
    # 데이터 로더 구성
    train_loader = DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,  # Mac MPS 환경에서의 멀티프로세싱 안정성을 위해 0 설정 권장
    )
    val_loader = DataLoader(
        dataset_val,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    test_loader = DataLoader(
        dataset_test,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    
    return train_loader, val_loader, test_loader
