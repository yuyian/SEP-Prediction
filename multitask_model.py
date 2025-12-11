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
    yreg_true = np.clip(yreg_true, -700, 700)
    yreg_pred = np.clip(yreg_pred, -700, 700)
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


    
def prepare_data_loaders(X_tensor, yreg_tensor, ycls_tensor,
                         feature_K, batch_size, device):
    
    X_np = X_tensor.cpu().numpy()
    ycls_np = ycls_tensor.cpu().numpy()
    selector = SelectKBest(score_func=f_classif, k=feature_K)
    X_sel = selector.fit_transform(X_np, ycls_np)
    X_sel_tensor = torch.tensor(X_sel, dtype=torch.float32).to(device)
    yreg_tensor = yreg_tensor.to(device)
    ycls_tensor = ycls_tensor.to(device)

    Dataset = TensorDataset(X_sel_tensor, yreg_tensor, ycls_tensor)
    Loader = DataLoader(Dataset, batch_size=batch_size,  shuffle=True)  
                             
    return Loader, selector, feature_K



def train_loop_MTM(train_loader, input_dim, output_dim,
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

    best_train_loss = float('inf')
    patience_counter = 0

    for epoch in range(max_epochs):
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

        model.eval()
        train_loss = 0
        with torch.no_grad():
            for xb, ybreg, ybcls in train_loader:
                xb, ybreg, ybcls = xb.to(device), ybreg.to(device), ybcls.to(device)
                reg_pred, cls_logits = model(xb)
                loss_reg = crit_reg(reg_pred, ybreg)/output_dim
                loss_cls = crit_cls(cls_logits.view(-1), ybcls.view(-1))+10*crit_cls2(cls_logits.view(-1), ybcls.view(-1))
                val_loss += (loss_reg+loss_cls).item()* xb.size(0)
 
        train_loss/= len(train_loader.dataset)
        scheduler.step(train_loss)

        if train_loss < best_train_loss:
            best_train_loss = train_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return model, best_train_loss

    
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
                     Xtrain_tensor, yregtrain_tensor, yclstrain_tensor, n_repeats=1,
                     device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                     LSTMTransformer=True,
                     max_epochs=1000, patiences=25, max_norm=1):

    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-7, 1e-3, log=True)
    dropout_prob = trial.suggest_float('dropout_prob', 0.1, 0.5)
    feature_K=Xtrain_tensor.shape[1]
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])

    output_dim = yregtrain_tensor.shape[1]

    train_losses = []
    for _ in range(n_repeats):
        train_loader, selector, input_dim = prepare_data_loaders(
            Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
            feature_K, batch_size, device)
    
        model, train_loss = train_loop_MTM(
            train_loader, input_dim, output_dim,
            lr, weight_decay, dropout_prob, # alpha, gamma,
            max_epochs, patiences, max_norm, device, LSTMTransformer)

        train_losses.append(train_loss)

    return sum(train_losses) / len(train_losses)



def threshold_chosen(model,selector, X_tensor, ycls_tensor, device):
    X_np = X_tensor.cpu().numpy()
    X_sel = selector.transform(X_np)
    X_sel_tensor = torch.tensor(X_sel, dtype=torch.float32).to(device)
    ycls_tensor = ycls_tensor.to(device)

    model.eval()
    with torch.no_grad():
        yreg_pred, logits = model(X_sel_tensor)
        ycls_prob = torch.sigmoid(logits).squeeze().cpu().numpy()
        ycls_true = ycls_tensor.cpu().numpy()

    best_threshold=0.5
    max_hss=-10
    best_ycls_pred = (ycls_prob > best_threshold).astype(int)

    for threshold in np.linspace(0.0, 1.0, 101):
        ycls_pred = (ycls_prob > threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(ycls_true, ycls_pred).ravel()
        denom = ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
        if denom == 0:
            hss = 0.0
        else:
            hss = 2.0 * (tp * tn - fp * fn) / denom
        if hss >= max_hss:
            max_hss = hss
            best_threshold = threshold
            best_ycls_pred = ycls_pred

    print('best_threshold=',best_threshold)
    return best_threshold


def threshold_chosen_GM(ycls_proba, ycls_true):
    best_threshold=0.5
    max_hss=-10
    best_ycls_pred = (ycls_proba > best_threshold).astype(int)

    for threshold in np.linspace(0.0, 1.0, 101):
        ycls_pred = (ycls_proba > threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(ycls_true, ycls_pred).ravel()
        denom = ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))
        if denom == 0:
            hss = 0.0
        else:
            hss = 2.0 * (tp * tn - fp * fn) / denom

        if hss >= max_hss:
            max_hss = hss
            best_threshold = threshold
            best_ycls_pred = ycls_pred
    print('best_threshold=',best_threshold)
    
    return best_threshold



def evaluate_model(model, selector, X_tensor, yreg_tensor, ycls_tensor, device, threshold=0.5,resultsOutput=False):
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
        ycls_pred = (ycls_prob > threshold).astype(int)
        ycls_true = ycls_tensor.cpu().numpy()
        
    if resultsOutput:
        yreg_true=np.expm1(yreg_true)
        yreg_pred=np.expm1(yreg_pred)
        
        return dict(yreg_pred=yreg_pred, ycls_pred=ycls_pred, ycls_prob=ycls_prob,
                    yreg_true=yreg_true, ycls_true=ycls_true)
    else:
        return evaluate(yreg_pred, ycls_pred, ycls_prob, yreg_true, ycls_true)


   
def train_evaluate_MTM(
        Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
        Xval_tensor, yregval_tensor, yclsval_tensor,
        Xtest_tensor, yregtest_tensor, yclstest_tensor, 
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        LSTMTransformer=True,threshold_select=True,
        feature_K=10, dropout_prob=0.3, n_repeats=10, 
        batch_size=64, lr=1e-4, weight_decay=1e-5, patiences=25, max_epochs=2000, max_norm=1, resultsOutput=False):

    output_dim = yregtrain_tensor.shape[1]
    thresholds, results_val, results_test = [], [], []

    for _ in range(n_repeats):
        train_loader, selector, input_dim = prepare_data_loaders(
            Xtrain_tensor, yregtrain_tensor, yclstrain_tensor,
            feature_K, batch_size, device)

        model, _ = train_loop_MTM(
            train_loader, input_dim, output_dim,
            lr, weight_decay, dropout_prob=dropout_prob, # alpha=alpha, gamma=gamma,  # fixed dropout here
            max_epochs=max_epochs, patience=patiences,
            max_norm=max_norm, device=device, LSTMTransformer=LSTMTransformer)
        
        if threshold_select:
            threshold=threshold_chosen(model, selector, Xval_tensor,yclsval_tensor, device)
        else:
            threshold=0.5

        thresholds.append(threshold)
        results_val.append(evaluate_model(model, selector, Xval_tensor, yregval_tensor, yclsval_tensor, device, threshold, resultsOutput))
        results_test.append(evaluate_model(model, selector, Xtest_tensor, yregtest_tensor, yclstest_tensor, device,threshold,resultsOutput))
    
    print('train_evaluate_MTM finished')
    
    return model, thresholds,results_val, results_test



