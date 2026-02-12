

%% =======================
%  1) Serie sintética
% =======================
rng(42);
N  = 1000;
t  = (1:N)';
trend  = 0.005*t;
season = 2*sin(2*pi*t/48) + 0.5*cos(2*pi*t/24);
noise  = 0.5*randn(N,1);
y_true = 10 + trend + season + noise;

%% =======================
%  2) Crear faltantes (MCAR + bloques)
% =======================
y_obs = y_true;
%%
% 
% $$e^{\pi i} + 1 = 0$$
% 

% MCAR 15%
mcar_ratio = 0.15;
idx_mcar   = rand(N,1) < mcar_ratio;

% Bloques (3 bloques de largo 20)
block_len    = 20;
block_starts = [150 450 750];
blk_mask     = false(N,1);
for b=1:numel(block_starts)
    blk_mask(block_starts(b):min(block_starts(b)+block_len-1,N)) = true;
end

mask = idx_mcar | blk_mask;
y_obs(mask) = NaN;

%% =======================
%  3) Métodos de imputación
% =======================
idx = ~isnan(y_obs);
ti  = t(~idx);            % tiempos a imputar
to  = t(idx);             % tiempos observados
yo  = y_obs(idx);

% Lineal
y_lin = y_obs;
y_lin(~idx) = interp1(to, yo, ti, 'linear', 'extrap');

% Spline cúbico (con extrapolación)
y_spl = y_obs;
y_spl(~idx) = interp1(to, yo, ti, 'spline', 'extrap');

% Polinómico (grado 5) – normalizando t para estabilidad
deg = 5;
t_norm  = (to - mean(to)) / std(to);
ti_norm = (ti - mean(to)) / std(to);
p       = polyfit(t_norm, yo, deg);
y_poly  = y_obs;
y_poly(~idx) = polyval(p, ti_norm);

% (Opcional) PCHIP/makima para evitar overshoot:
% y_mak = y_obs; y_mak(~idx) = interp1(to, yo, ti, 'makima');

%% =======================
%  4) Métricas (RMSE, MAE, ΔVar, ΔACF)
% =======================
true_miss = y_true(~idx);
rmse = @(a,b) sqrt(mean((a-b).^2));
mae  = @(a,b) mean(abs(a-b));
% Inicializar estructura
res = struct();
% Errores
res.lin.RMSE  = rmse(y_lin(~idx),  true_miss);
res.lin.MAE   = mae (y_lin(~idx),  true_miss);
res.spl.RMSE  = rmse(y_spl(~idx),  true_miss);
res.spl.MAE   = mae (y_spl(~idx),  true_miss);
res.poly.RMSE = rmse(y_poly(~idx), true_miss);
res.poly.MAE  = mae (y_poly(~idx), true_miss);
% Preservación de varianza
res.lin.VarRatio  = var(y_lin,'omitnan')/var(y_true);
res.spl.VarRatio  = var(y_spl,'omitnan')/var(y_true);
res.poly.VarRatio = var(y_poly,'omitnan')/var(y_true);
% ΔACF (retardos 1..12) usando xcorr
maxLag = 12;
acf = @(x,m) xcorr(x-mean(x), m, 'coeff');
acf_true = acf(y_true, maxLag);
acf_lin  = acf(y_lin,  maxLag);
acf_spl  = acf(y_spl,  maxLag);
acf_poly = acf(y_poly, maxLag);
% Tomar solo retardos positivos
acf_true = acf_true(maxLag+1:end);
acf_lin  = acf_lin(maxLag+1:end);
acf_spl  = acf_spl(maxLag+1:end);
acf_poly = acf_poly(maxLag+1:end);
deltaACF = @(a,b) mean(abs(a(2:end)-b(2:end))); % ignora lag 0
res.lin.dACF  = deltaACF(acf_true, acf_lin);
res.spl.dACF  = deltaACF(acf_true, acf_spl);
res.poly.dACF = deltaACF(acf_true, acf_poly);

disp(res);

%% =======================
%  5) Visualización
% =======================
figure;
subplot(2,1,1);
plot(t, y_true, 'k-', 'DisplayName','Verdadero'); hold on;
plot(t, y_obs, 'rx', 'DisplayName','Observado (faltantes)');
legend; title('Serie y faltantes'); grid on;

subplot(2,1,2);
plot(t, y_true, 'k-',  'DisplayName','Verdadero'); hold on;
plot(t, y_lin,  'b-',  'DisplayName','Lineal');
plot(t, y_spl,  'g--', 'DisplayName','Spline cúbico');
plot(t, y_poly, 'm-.', 'DisplayName','Polinómico (deg=5)');
legend; title('Comparación de imputaciones'); grid on;

%% =======================
%  6) Tabla de resultados
% =======================
methods = {'Lineal'; 'Spline'; 'Polinómico'};
RMSE    = [res.lin.RMSE;  res.spl.RMSE;  res.poly.RMSE];
MAE     = [res.lin.MAE;   res.spl.MAE;   res.poly.MAE];
VarRatio= [res.lin.VarRatio; res.spl.VarRatio; res.poly.VarRatio];
dACF    = [res.lin.dACF;  res.spl.dACF;  res.poly.dACF];

T = table(methods, RMSE, MAE, VarRatio, dACF)

% Si quieres exportar la tabla a Excel o CSV:
writetable(T, 'resultados_imputacion.xlsx');   % Excel
% writetable(T, 'resultados_imputacion.csv');  % CSV