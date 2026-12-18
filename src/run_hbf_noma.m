clc; clear; close all;

% FCS-HBF-NOMA (LOS) Sum-Rate Simulation across K = 3, 6, 10 users
user_cases = [3, 6, 10];
SNR_dB = 0:5:40;
SNR = 10.^(SNR_dB / 10);
num_trials = 200;

fc = 28e9;                 % mmWave carrier frequency (28 GHz)
lambda = 3e8 / fc;
d = lambda / 2;            % Element spacing
noise_power = 1;

output_dir = fullfile(fileparts(mfilename('fullpath')), '..', 'results');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

for c = 1:length(user_cases)
    K = user_cases(c);
    Nt = max(16, K);       % Ensure sufficient transmit antennas for K = 6, 10
    NRF = K;               % Number of RF chains

    sum_rate_SIC_avg = zeros(size(SNR));
    sum_rate_ZF_avg  = zeros(size(SNR));

    for t = 1:num_trials
        angles = linspace(-60, 60, K);

        % ULA array response vectors
        At = zeros(Nt, K);
        for k = 1:K
            theta = angles(k) * pi / 180;
            At(:, k) = exp(1j * 2 * pi * d * (0:Nt-1)' * sin(theta) / lambda) / sqrt(Nt);
        end

        % LOS channel matrix
        H = zeros(K, Nt);
        for k = 1:K
            alpha = (randn + 1j * randn) / sqrt(2);
            H(k, :) = alpha * At(:, k)';
        end

        % Hybrid precoding (Analog + Digital)
        FRF = At(:, 1:NRF);
        FBB = pinv(FRF) * H';
        norm_factor = norm(FRF * FBB, 'fro');
        if norm_factor > 0
            FBB = FBB / norm_factor;
        end

        Heff = H * FRF * FBB;

        for i = 1:length(SNR)
            P = SNR(i);

            % SIC (weakest to strongest power allocation)
            powers = P ./ (2.^(0:K-1));
            rate_SIC = zeros(1, K);
            for k = 1:K
                if k < K
                    interf = sum(powers(k+1:end) .* abs(Heff(k, k+1:end)).^2);
                else
                    interf = 0;
                end
                SINR_sic = (powers(k) * abs(Heff(k, k))^2) / (noise_power + interf);
                rate_SIC(k) = log2(1 + SINR_sic);
            end
            sum_rate_SIC_avg(i) = sum_rate_SIC_avg(i) + sum(rate_SIC);

            % ZF
            rate_ZF = zeros(1, K);
            for k = 1:K
                SINR_zf = (P / K) * abs(Heff(k, k))^2 / noise_power;
                rate_ZF(k) = log2(1 + SINR_zf);
            end
            sum_rate_ZF_avg(i) = sum_rate_ZF_avg(i) + sum(rate_ZF);
        end
    end

    sum_rate_SIC = sum_rate_SIC_avg / num_trials;
    sum_rate_ZF  = sum_rate_ZF_avg  / num_trials;

    fig = figure('Visible', 'off');
    plot(SNR_dB, sum_rate_SIC, '-o', 'LineWidth', 2); hold on;
    plot(SNR_dB, sum_rate_ZF,  '-s', 'LineWidth', 2);
    grid on;
    xlabel('SNR (dB)');
    ylabel('Sum Rate (bps/Hz)');
    title(sprintf('FCS-HBF-NOMA (LOS) - K = %d Users', K));
    legend('SIC HBF', 'ZF HBF', 'Location', 'northwest');

    saveas(fig, fullfile(output_dir, sprintf('sum_rate_K%d.png', K)));
    close(fig);
end
