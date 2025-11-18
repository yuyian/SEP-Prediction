import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, roc_auc_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import optuna


class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification.
    Args:
        alpha (float or list/tuple): Class weighting factor(s). 
        gamma (float): Focusing parameter.
        reduction (str): 'none', 'mean', or 'sum'.
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce)

        if isinstance(self.alpha, (list, tuple)):
            alpha_tensor = torch.tensor(self.alpha, device=inputs.device, dtype=inputs.dtype)
            alpha_factor = alpha_tensor[targets.long()]
        else:
            alpha_factor = self.alpha

        focal_loss = alpha_factor * (1 - pt) ** self.gamma * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
            
        
def evaluate(yreg_pred, ycls_pred, ycls_prob, yreg_true, ycls_true):
    yreg_true=np.expm1(yreg_true)
    yreg_pred=np.expm1(yreg_pred)
    mse = mean_squared_error(yreg_true, yreg_pred)
    r2 = r2_score(yreg_true, yreg_pred)
    accuracy = accuracy_score(ycls_true, ycls_pred)
    rocauc = roc_auc_score(ycls_true, ycls_prob)

    # Confusion matrix + skill scores
    cm=confusion_matrix(ycls_true, ycls_pred)
    TN, FP, FN, TP = cm.ravel()
    precision = TP / (TP + FP) if (TP + FP) else 0
    fpr = FP / (FP + TN) if (FP + TN) else 0
    recall = TP / (TP + FN) if (TP + FN) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    pod = recall
    far = FP / (TP + FP) if (TP + FP) else 0
    tss = recall - fpr
    hss = (2 * (TP * TN - FP * FN)) / ( (TP + FN) * (FN + TN) + (TP + FP) * (FP + TN))
    
    print(cm)
    print(f"MSE={mse:.4f}, R²={r2:.4f}, Acc={accuracy:.4f}, AUC={rocauc:.4f}, TSS={tss:.4f}, HSS={hss:.4f}")

    return dict(mse=mse, r2=r2, accuracy=accuracy, rocauc=rocauc, 
                precision=precision,fpr=fpr,f1=f1,recall=recall, 
                pod=pod,far=far, tss=tss, hss=hss,
                yreg_pred=yreg_pred,ycls_pred=ycls_pred,ycls_prob=ycls_prob,
                yreg_true=yreg_true, ycls_true=ycls_true)


def evaluate_model(model, selector, X_tensor, yreg_tensor, ycls_tensor, device):
    X_np = X_tensor.cpu().numpy()
    X_sel = selector.transform(X_np)
    X_sel_tensor = torch.tensor(X_sel, dtype=torch.float32).to(device)

    yreg_tensor = yreg_tensor.to(device)
    ycls_tensor = ycls_tensor.to(device)

    model.eval()
    with torch.no_grad():
        yreg_pred, logits = model(X_sel_tensor)
        ycls_prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        yreg_pred = yreg_pred.cpu().numpy()
        yreg_true = yreg_tensor.cpu().numpy()
        ycls_pred = (ycls_prob > 0.5).astype(int)
        ycls_true = ycls_tensor.cpu().numpy()
     
    return evaluate(yreg_pred, ycls_pred, ycls_prob, yreg_true, ycls_true)

def outputResults_model(model, selector, X_tensor, yreg_tensor, yclstensor, device):
    X_np = X_tensor.cpu().numpy()
    X_sel = selector.transform(X_np)
    X_sel_tensor = torch.tensor(X_sel, dtype=torch.float32).to(device)

    yreg_tensor = yreg_tensor.to(device)
    yclstensor = yclstensor.to(device)

    model.eval()
    with torch.no_grad():
        yreg_pred, logits = model(X_sel_tensor)
        ycl_prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        yreg_pred = yreg_pred.cpu().numpy()
        yreg_true = yreg_tensor.cpu().numpy()
        ycl_pred = (ycl_prob > 0.5).astype(int)
        ycl_true = yclstensor.cpu().numpy()
        
    yreg_true=np.expm1(yreg_true)
    yreg_pred=np.expm1(yreg_pred)
    
    return dict(yreg_pred=yreg_pred, ycl_pred=ycl_pred, ycl_prob=ycl_prob,
                yreg_true=yreg_true, ycl_true=ycl_true)
    
def prepare_data_loaders(Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
                         Xval_tensor, yregval_tensor, yclsval_tensor,
                         feature_K, batch_size, device):
    
    num_pos = (yclstrain_tensor == 1).sum().item()
    num_neg = (yclstrain_tensor == 0).sum().item()
    sample_weights = torch.where(yclstrain_tensor == 1,
                                 torch.tensor(num_neg / (num_pos + 1e-8)),
                                 torch.tensor(1.0))
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    num_pos = (yclsval_tensor == 1).sum().item()
    num_neg = (yclsval_tensor == 0).sum().item()
    sample_weights = torch.where(yclsval_tensor == 1,
                                 torch.tensor(num_neg / (num_pos + 1e-8)),
                                 torch.tensor(1.0))
    sampler2 = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    Xtrain_np = Xtrain_tensor.cpu().numpy()
    yclstrain_np = yclstrain_tensor.cpu().numpy()
    Xval_np = Xval_tensor.cpu().numpy()

    selector = SelectKBest(score_func=f_classif, k=feature_K)
    Xtrain_sel = selector.fit_transform(Xtrain_np, yclstrain_np)
    Xval_sel = selector.transform(Xval_np)

    Xtrain_sel_tensor = torch.tensor(Xtrain_sel, dtype=torch.float32).to(device)
    Xval_sel_tensor = torch.tensor(Xval_sel, dtype=torch.float32).to(device)

    yregtrain_tensor = yregtrain_tensor.to(device)
    yclstrain_tensor = yclstrain_tensor.to(device)
    yregval_tensor = yregval_tensor.to(device)
    yclsval_tensor = yclsval_tensor.to(device)

    train_dataset = TensorDataset(Xtrain_sel_tensor, yregtrain_tensor, yclstrain_tensor)
    val_dataset = TensorDataset(Xval_sel_tensor, yregval_tensor, yclsval_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) 
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True) 
    
    
    
    return train_loader, val_loader, selector, feature_K



def train_loop_MTM(train_loader, val_loader, input_dim, output_dim,
                   lr, weight_decay, dropout_prob, 
                   max_epochs, patience, max_norm, device, LSTMTransformer):

    if LSTMTransformer:
        model = MultiTaskModel_LSTMTransformer(input_dim, output_dim, dropout_prob=dropout_prob).to(device)
    else:
        model = MultiTaskModel(input_dim, output_dim, dropout_prob=dropout_prob).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    crit_reg = nn.MSELoss()
    crit_cls2 = FocalLoss(gamma=2, alpha=0.25,reduction='mean')
    crit_cls = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(max_epochs):
        # Training phase
        model.train()
        for xb, ybreg, ybcls in train_loader:
            xb, ybreg, ybcls = xb.to(device), ybreg.to(device), ybcls.to(device)
            optimizer.zero_grad()
            reg_pred, _ = model(xb)
            loss_reg = crit_reg(reg_pred, ybreg) /output_dim
            _, cls_logits = model(xb)
            loss_cls = crit_cls(cls_logits.view(-1), ybcls.view(-1))+10*crit_cls2(cls_logits.view(-1), ybcls.view(-1))
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            loss_all=loss_reg+loss_cls
            loss_all.backward()
            optimizer.step()

        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, ybreg, ybcls in val_loader:
                xb, ybreg, ybcls = xb.to(device), ybreg.to(device), ybcls.to(device)
                reg_pred, cls_logits = model(xb)
                loss_reg = crit_reg(reg_pred, ybreg)/output_dim
                loss_cls = crit_cls(cls_logits.view(-1), ybcls.view(-1))+10*crit_cls2(cls_logits.view(-1), ybcls.view(-1))
                val_loss += (loss_reg+loss_cls).item()* xb.size(0)
 
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return model, best_val_loss

    
class MultiTaskModel(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_prob=0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout_prob),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout_prob),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(dropout_prob),
            nn.Linear(64, 16), nn.LayerNorm(16), nn.ReLU()
        )
        self.reg_head = nn.Linear(16, output_dim)
        self.cls_head = nn.Linear(16, 1)

    def forward(self, x):
        feat = self.shared(x)
        return self.reg_head(feat), self.cls_head(feat)





class MultiTaskModel_LSTMTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_prob=0.3, lstm_hidden_dim=64, transformer_dim=16, nhead=4, num_transformer_layers=1):
        super().__init__()

        self.lstm = nn.LSTM(input_dim, lstm_hidden_dim, batch_first=True, bidirectional=False)
        self.pos_encoder = nn.Sequential( nn.LayerNorm(lstm_hidden_dim), nn.Dropout(dropout_prob))
        encoder_layer = nn.TransformerEncoderLayer(d_model=lstm_hidden_dim, nhead=nhead, 
                                                   dropout=dropout_prob,batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        self.fc = nn.Sequential(
            nn.LayerNorm(lstm_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(lstm_hidden_dim, transformer_dim),
            nn.LayerNorm(transformer_dim),
            nn.ReLU()
        )

        self.reg_head = nn.Linear(transformer_dim, output_dim)
        self.cls_head = nn.Linear(transformer_dim, 1)

    def forward(self, x):
        """
        x shape: (batch_size, seq_len, input_dim)
        If your input currently is (batch_size, input_dim), unsqueeze seq_len=1.
        """

        if x.dim() == 2:
            x = x.unsqueeze(1)
            
            
        lstm_out, _ = self.lstm(x)  # (batch_size, seq_len, lstm_hidden_dim)
        lstm_out = self.pos_encoder(lstm_out)

        transformer_input = lstm_out.permute(1, 0, 2)
        transformer_out = self.transformer_encoder(transformer_input)
        transformer_out = transformer_out.permute(1, 0, 2)  # back to (batch_size, seq_len, lstm_hidden_dim)

        feat = transformer_out[:, -1, :]
        feat = self.fc(feat)

        return self.reg_head(feat), self.cls_head(feat)


    
def optuna_objective_MTM(trial,
                     Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
                     Xval_tensor, yregval_tensor, yclsval_tensor,
                     Xtest_tensor, yregtest_tensor, yclstest_tensor,
                     n_repeats=1,
                     device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                     LSTMTransformer=True,
                     max_epochs=1000, patiences=25, max_norm=1):

    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-7, 1e-3, log=True)
    dropout_prob = trial.suggest_float('dropout_prob', 0.1, 0.5)
    feature_K=Xtrain_tensor.shape[1]
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])

    output_dim = yregtrain_tensor.shape[1]

    val_losses = []
    for _ in range(n_repeats):
        train_loader, val_loader, selector, input_dim = prepare_data_loaders(
            Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
            Xval_tensor, yregval_tensor, yclsval_tensor,
            feature_K, batch_size, device)
    
        model, val_loss = train_loop_MTM(
            train_loader, val_loader, input_dim, output_dim,
            lr, weight_decay, dropout_prob, # alpha, gamma,
            max_epochs, patiences, max_norm, device, LSTMTransformer)

        val_losses.append(val_loss)

    return sum(val_losses) / len(val_losses)


def train_evaluate_MTM(
        Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
        Xval_tensor, yregval_tensor, yclsval_tensor,
        Xtest_tensor, yregtest_tensor, yclstest_tensor, 
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        LSTMTransformer=True,
        feature_K=10, dropout_prob=0.3, n_repeats=10, 
        batch_size=64, lr=1e-4, weight_decay=1e-5, patiences=25, max_epochs=2000, max_norm=1):

    output_dim = yregtrain_tensor.shape[1]
    results_train, results_val, results_test = [], [], []

    for _ in range(n_repeats):
        train_loader, val_loader, selector, input_dim = prepare_data_loaders(
            Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
            Xval_tensor, yregval_tensor, yclsval_tensor,
            feature_K, batch_size, device)

        model, _ = train_loop_MTM(
            train_loader, val_loader, input_dim, output_dim,
            lr, weight_decay, dropout_prob=dropout_prob, 
            max_epochs=max_epochs, patience=patiences,
            max_norm=max_norm, device=device, LSTMTransformer=LSTMTransformer)

        results_train.append(evaluate_model(model, selector, Xtrain_tensor, yregtrain_tensor, yclstrain_tensor, device))
        results_val.append(evaluate_model(model, selector, Xval_tensor, yregval_tensor, yclsval_tensor, device))
        results_test.append(evaluate_model(model, selector, Xtest_tensor, yregtest_tensor, yclstest_tensor, device))

    return model, results_train, results_val, results_test


def train_outputResults_MTM(
        Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
        Xval_tensor, yregval_tensor, yclsval_tensor,
        Xtest_tensor, yregtest_tensor, yclstest_tensor, 
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        LSTMTransformer=True,
        feature_K=10, dropout_prob=0.3, n_repeats=10, 
        batch_size=64, lr=1e-4, weight_decay=1e-5, patiences=25, max_epochs=2000, max_norm=1):

    output_dim = yregtrain_tensor.shape[1]
    results_train, results_val, results_test = [], [], []

    for _ in range(n_repeats):
        train_loader, val_loader, selector, input_dim = prepare_data_loaders(
            Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
            Xval_tensor, yregval_tensor, yclsval_tensor,
            feature_K, batch_size, device)

        model, _ = train_loop_MTM(
            train_loader, val_loader, input_dim, output_dim,
            lr, weight_decay, dropout_prob=dropout_prob, 
            max_epochs=max_epochs, patience=patiences,
            max_norm=max_norm, device=device, LSTMTransformer=LSTMTransformer)

        results_train.append(outputResults_model(model, selector, Xtrain_tensor, yregtrain_tensor, yclstrain_tensor, device))
        results_val.append(outputResults_model(model, selector, Xval_tensor, yregval_tensor, yclsval_tensor, device))
        results_test.append(outputResults_model(model, selector, Xtest_tensor, yregtest_tensor, yclstest_tensor, device))

    return model, results_train, results_val, results_test




