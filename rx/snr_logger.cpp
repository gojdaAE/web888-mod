#include "snr_logger.h"

#include "types.h"
#include "config.h"
#include "kiwi.h"
#include "clk.h"
#include "misc.h"
#include "coroutines.h"
#include "rx.h"
#include "rx_waterfall.h"
#include "peri.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct SnrLogPoint {
    int64_t ts;
    float snr_db;
    float sig_db;
    float noise_db;
};

struct SnrLoggerState {
    std::mutex mtx;
    std::atomic<bool> enabled{false};
    std::atomic<bool> force_sample{false};
    std::atomic<bool> cfg_dirty{false};

    double freq_khz = 4625.0;
    int bw_hz = 3000;
    int interval_sec = 60;
    int keep_days = 7;
    std::string label = "UVB-76";
    std::string location;
    bool has_latlon = false;
    double lat = 0.0;
    double lon = 0.0;

    bool in_band = false;
    float cur_snr = 0.0f;
    float cur_sig = -120.0f;
    float cur_noise = -120.0f;
    int64_t last_ts = 0;

    std::vector<SnrLogPoint> points;
    bool task_started = false;
};

SnrLoggerState g_snr;

constexpr size_t kMaxPoints = 25000;

std::string snr_conf_path() {
    return std::string(DIR_CFG) + "/snr_logger.conf";
}

std::string snr_csv_path() {
    return std::string(DIR_CFG) + "/snr_logger.csv";
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            continue;
        } else if ((unsigned char)c >= 0x20) {
            out.push_back(c);
        }
    }
    return out;
}

void snr_prune_locked(int64_t now_sec) {
    const int64_t cutoff = now_sec - (int64_t)g_snr.keep_days * 86400LL;
    size_t keep_from = 0;
    while (keep_from < g_snr.points.size() && g_snr.points[keep_from].ts < cutoff) {
        keep_from++;
    }
    if (keep_from > 0) {
        g_snr.points.erase(g_snr.points.begin(), g_snr.points.begin() + (ptrdiff_t)keep_from);
    }
    if (g_snr.points.size() > kMaxPoints) {
        const size_t drop = g_snr.points.size() - kMaxPoints;
        g_snr.points.erase(g_snr.points.begin(), g_snr.points.begin() + (ptrdiff_t)drop);
    }
}

void snr_save_conf_locked() {
    FILE* f = fopen(snr_conf_path().c_str(), "wb");
    if (!f) return;
    fprintf(f, "enabled=%d\n", g_snr.enabled.load() ? 1 : 0);
    fprintf(f, "label=%s\n", g_snr.label.c_str());
    fprintf(f, "freq_khz=%.3f\n", g_snr.freq_khz);
    fprintf(f, "bw_hz=%d\n", g_snr.bw_hz);
    fprintf(f, "interval_sec=%d\n", g_snr.interval_sec);
    fprintf(f, "keep_days=%d\n", g_snr.keep_days);
    fprintf(f, "location=%s\n", g_snr.location.c_str());
    if (g_snr.has_latlon) {
        fprintf(f, "lat=%.6f\n", g_snr.lat);
        fprintf(f, "lon=%.6f\n", g_snr.lon);
    }
    fclose(f);
}

void snr_load_conf_locked() {
    FILE* f = fopen(snr_conf_path().c_str(), "rb");
    if (!f) return;
    char line[512];
    bool got_lat = false, got_lon = false;
    double tmp_lat = 0.0, tmp_lon = 0.0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        char* eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        const char* k = line;
        const char* v = eq + 1;
        if (strcmp(k, "enabled") == 0) g_snr.enabled.store(atoi(v) != 0);
        else if (strcmp(k, "label") == 0) g_snr.label = v;
        else if (strcmp(k, "freq_khz") == 0) g_snr.freq_khz = atof(v);
        else if (strcmp(k, "bw_hz") == 0) g_snr.bw_hz = CLAMP(atoi(v), 200, 20000);
        else if (strcmp(k, "interval_sec") == 0) g_snr.interval_sec = CLAMP(atoi(v), 10, 3600);
        else if (strcmp(k, "keep_days") == 0) g_snr.keep_days = CLAMP(atoi(v), 1, 90);
        else if (strcmp(k, "location") == 0) g_snr.location = v;
        else if (strcmp(k, "lat") == 0 && v[0]) { tmp_lat = atof(v); got_lat = true; }
        else if (strcmp(k, "lon") == 0 && v[0]) { tmp_lon = atof(v); got_lon = true; }
    }
    fclose(f);
    if (got_lat && got_lon && fabs(tmp_lat) <= 90.0 && fabs(tmp_lon) <= 180.0) {
        g_snr.has_latlon = true;
        g_snr.lat = tmp_lat;
        g_snr.lon = tmp_lon;
    }
}

void snr_load_csv_locked() {
    g_snr.points.clear();
    FILE* f = fopen(snr_csv_path().c_str(), "rb");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == 't' || line[0] == '#') continue; // header
        char ts_str[64] = {};
        long long epoch = 0;
        float snr = 0.0f, sig = -120.0f, nf = -120.0f;
        if (sscanf(line, "%63[^,],%lld,%f,%f,%f", ts_str, &epoch, &snr, &sig, &nf) == 5) {
            if (epoch > 0) {
                g_snr.points.push_back({ (int64_t)epoch, snr, sig, nf });
            }
        }
    }
    fclose(f);
    snr_prune_locked((int64_t)time(NULL));
    if (!g_snr.points.empty()) {
        const auto& last = g_snr.points.back();
        g_snr.last_ts = last.ts;
        g_snr.cur_snr = last.snr_db;
        g_snr.cur_sig = last.sig_db;
        g_snr.cur_noise = last.noise_db;
    }
}

void snr_append_csv_point(const SnrLogPoint& pt) {
    bool need_hdr = false;
    FILE* chk = fopen(snr_csv_path().c_str(), "rb");
    if (!chk) need_hdr = true;
    else fclose(chk);

    FILE* f = fopen(snr_csv_path().c_str(), "ab");
    if (!f) return;
    if (need_hdr) {
        fprintf(f, "timestamp_utc,epoch_sec,snr_db,sig_db,noise_db\n");
    }
    time_t t = (time_t)pt.ts;
    struct tm tm_utc;
    gmtime_r(&t, &tm_utc);
    char tbuf[32];
    strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    fprintf(f, "%s,%lld,%.2f,%.2f,%.2f\n",
            tbuf, (long long)pt.ts, pt.snr_db, pt.sig_db, pt.noise_db);
    fclose(f);
}

std::string snr_build_cfg_json_locked() {
    const double scale_lo = freq_offset_kHz;
    const double scale_hi = freq_offset_kHz + (double)ui_srate / 1000.0;
    const bool in_b = (g_snr.freq_khz >= scale_lo + 5.0 && g_snr.freq_khz <= scale_hi - 5.0);
    g_snr.in_band = in_b;

    char buf[1024];
    std::string lat_s = g_snr.has_latlon ? std::to_string(g_snr.lat) : "null";
    std::string lon_s = g_snr.has_latlon ? std::to_string(g_snr.lon) : "null";
    snprintf(buf, sizeof(buf),
             "{\"enabled\":%d,\"freq_khz\":%.3f,\"label\":\"%s\",\"bw_hz\":%d,"
             "\"interval_sec\":%d,\"keep_days\":%d,\"location\":\"%s\","
             "\"lat\":%s,\"lon\":%s,\"in_band\":%d,"
             "\"scale_lo_khz\":%.3f,\"scale_hi_khz\":%.3f,"
             "\"cur_snr\":%.2f,\"cur_sig\":%.2f,\"cur_noise\":%.2f,"
             "\"count\":%zu,\"last_ts\":%lld}",
             g_snr.enabled.load() ? 1 : 0,
             g_snr.freq_khz,
             json_escape(g_snr.label).c_str(),
             g_snr.bw_hz,
             g_snr.interval_sec,
             g_snr.keep_days,
             json_escape(g_snr.location).c_str(),
             lat_s.c_str(),
             lon_s.c_str(),
             in_b ? 1 : 0,
             scale_lo,
             scale_hi,
             g_snr.cur_snr,
             g_snr.cur_sig,
             g_snr.cur_noise,
             g_snr.points.size(),
             (long long)g_snr.last_ts);
    return std::string(buf);
}

bool snr_measure_once(double freq_khz, int bw_hz, float* out_snr, float* out_sig, float* out_noise) {
    if (!WF_SHMEM || !WF_SHMEM->hw_dft_plan) return false;

    const double base_hz = (freq_khz - freq_offset_kHz) * 1000.0;
    const double fs_ui = (double)ui_srate;
    if (base_hz < 5000.0 || base_hz > fs_ui - 5000.0) return false;

    const double adc_clk = adc_clock_system();
    if (adc_clk < 1000000.0) return false;

    // Pick a crisp zoom (~240..480 kHz span, ~17..34 ms capture per block -> zero user impact)
    const int zoom = (fs_ui >= 45000000.0) ? 7 : 6;
    const int zm1 = zoom - 1; // WF_USING_HALF_CIC == 2
    const int decim = 1 << zm1;
    const int fft_used = WF_C_NFFT / (WF_USING_HALF_FFT * WF_USING_HALF_CIC); // 2048 useful bins
    const double span_hz = adc_clk / 2.0 / (double)(1 << zoom);
    double start_hz = base_hz - span_hz * 0.5;
    if (start_hz < 0.0) start_hz = 0.0;
    if (start_hz + span_hz > fs_ui) start_hz = std::max<double>(0.0, fs_ui - span_hz);

    const bool inv = kiwi.spectral_inversion;
    const double hw_start_hz = inv ? std::max<double>(0.0, fs_ui - span_hz - start_hz) : start_hz;
    const u64_t i_offset = (u64_t)(s64_t)((hw_start_hz / adc_clk) * pow(2.0, 48));

    static iq_t* s_raw = NULL;
    static fftwf_complex* s_in = NULL;
    static fftwf_complex* s_out = NULL;
    if (!s_raw) {
        s_raw = (iq_t*)malloc(sizeof(iq_t) * WF_C_NSAMPS);
        s_in = fftwf_alloc_complex(WF_C_NSAMPS);
        s_out = fftwf_alloc_complex(WF_C_NFFT);
    }
    if (!s_raw || !s_in || !s_out) return false;

    float pwr_acc[WF_C_NFFT / 4];
    memset(pwr_acc, 0, sizeof(pwr_acc));
    const float* win = WF_SHMEM->window_function[WINF_WF_BLACKMAN_HARRIS];

    // 2 quick averaged FPGA captures (~34 ms total)
    const int n_avgs = 2;
    const int tag_chan = MAX_RX_CHANS + 1;
    for (int a = 0; a < n_avgs; a++) {
        int wf_chan = fpga_get_wf(tag_chan);
        if (wf_chan < 0) return false;
        fpga_wf_param(wf_chan, decim, i_offset);
        fpga_reset_wf(wf_chan, false);
        fpga_read_wf(wf_chan, s_raw, sizeof(iq_t) * WF_C_NSAMPS);
        fpga_free_wf(wf_chan, tag_chan);

        for (int i = 0; i < WF_C_NSAMPS; i++) {
            s_in[i][0] = (float)(s4_t)(s2_t)s_raw[i].i * win[i];
            s_in[i][1] = (float)(s4_t)(s2_t)s_raw[i].q * win[i];
        }
        fftwf_execute_dft(WF_SHMEM->hw_dft_plan, s_in, s_out);

        for (int k = 0; k < fft_used; k++) {
            const float comp = WF_SHMEM->CIC_comp[k];
            const float re = s_out[k][0] * comp;
            const float im = s_out[k][1] * comp;
            pwr_acc[k] += re * re + im * im;
        }
        TaskSleepMsec(5);
    }

    const float inv_avg = 1.0f / (float)n_avgs;
    for (int k = 0; k < fft_used; k++) pwr_acc[k] *= inv_avg;

    const double df = span_hz / (double)fft_used;
    int b_c = (int)llround((base_hz - start_hz) / df);
    if (inv) b_c = (fft_used - 1) - b_c;
    if (b_c < 8 || b_c >= fft_used - 8) return false;

    const int b_half = std::max(1, (int)ceil((0.5 * (double)bw_hz) / df));
    const int b_guard = b_half + std::max(2, b_half / 2);
    const int b_wing = std::max(24, std::min(160, (int)ceil(30000.0 / df)));
    const int b_outer = b_guard + b_wing;

    float sig_peak = 0.0f;
    for (int k = std::max(2, b_c - b_half); k <= std::min(fft_used - 3, b_c + b_half); k++) {
        if (pwr_acc[k] > sig_peak) sig_peak = pwr_acc[k];
    }

    std::vector<float> wing_vals;
    wing_vals.reserve((size_t)(2 * b_wing + 4));
    for (int k = std::max(2, b_c - b_outer); k <= std::min(fft_used - 3, b_c - b_guard); k++) {
        wing_vals.push_back(pwr_acc[k]);
    }
    for (int k = std::max(2, b_c + b_guard); k <= std::min(fft_used - 3, b_c + b_outer); k++) {
        wing_vals.push_back(pwr_acc[k]);
    }
    if (wing_vals.empty()) return false;

    std::nth_element(wing_vals.begin(), wing_vals.begin() + (ptrdiff_t)(wing_vals.size() / 2), wing_vals.end());
    const float noise_med = wing_vals[wing_vals.size() / 2];

    const float fft_scale = 5.0f / ((float)fft_used * (float)fft_used);
    const float cal_off = -0.08f + (float)waterfall_cal;
    const float sig_db = 10.0f * log10f_fast(sig_peak * fft_scale + 1e-30f) + cal_off;
    const float noise_db = 10.0f * log10f_fast(noise_med * fft_scale + 1e-30f) + cal_off;
    const float snr_db = std::max(0.0f, sig_db - noise_db);

    *out_snr = snr_db;
    *out_sig = sig_db;
    *out_noise = noise_db;
    return true;
}

void snr_logger_task(void* param) {
    (void)param;
    TaskSleepSec(5);

    int64_t next_due = 0;
    while (1) {
        const bool is_en = g_snr.enabled.load();
        const bool forced = g_snr.force_sample.exchange(false);
        const int64_t now_sec = (int64_t)time(NULL);

        if (!is_en && !forced) {
            next_due = 0;
            TaskSleepMsec(500);
            continue;
        }

        double tgt_khz = 4625.0;
        int bw = 3000;
        int iv = 60;
        {
            std::lock_guard<std::mutex> lk(g_snr.mtx);
            tgt_khz = g_snr.freq_khz;
            bw = g_snr.bw_hz;
            iv = g_snr.interval_sec;
        }

        if (forced || next_due == 0 || now_sec >= next_due) {
            float snr = 0.0f, sig = -120.0f, nf = -120.0f;
            if (snr_measure_once(tgt_khz, bw, &snr, &sig, &nf)) {
                SnrLogPoint pt{ now_sec, snr, sig, nf };
                {
                    std::lock_guard<std::mutex> lk(g_snr.mtx);
                    g_snr.in_band = true;
                    g_snr.cur_snr = snr;
                    g_snr.cur_sig = sig;
                    g_snr.cur_noise = nf;
                    g_snr.last_ts = now_sec;
                    g_snr.points.push_back(pt);
                    snr_prune_locked(now_sec);
                }
                snr_append_csv_point(pt);
            } else {
                std::lock_guard<std::mutex> lk(g_snr.mtx);
                g_snr.in_band = false;
            }
            next_due = now_sec + (int64_t)iv;
        }

        TaskSleepMsec(500);
    }
}

} // namespace

void snr_logger_init() {
    std::lock_guard<std::mutex> lk(g_snr.mtx);
    snr_load_conf_locked();
    snr_load_csv_locked();
    if (!g_snr.task_started) {
        g_snr.task_started = true;
        CreateTask(snr_logger_task, 0, LOWEST_PRIORITY);
    }
}

void snr_logger_get_cfg_json(char* out, size_t out_sz) {
    if (!out || out_sz == 0) return;
    std::lock_guard<std::mutex> lk(g_snr.mtx);
    std::string js = snr_build_cfg_json_locked();
    snprintf(out, out_sz, "%s", js.c_str());
}

bool snr_logger_save_kv(const char* kv_text, char* errbuf, size_t errbuf_sz) {
    if (!kv_text) {
        if (errbuf && errbuf_sz) snprintf(errbuf, errbuf_sz, "empty payload");
        return false;
    }
    std::lock_guard<std::mutex> lk(g_snr.mtx);
    bool got_lat = false, got_lon = false;
    double tmp_lat = 0.0, tmp_lon = 0.0;
    bool saw_lat_field = false, saw_lon_field = false;

    const char* p = kv_text;
    while (*p) {
        const char* nl = strchr(p, '\n');
        std::string line = nl ? std::string(p, (size_t)(nl - p)) : std::string(p);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t eq = line.find('=');
        if (eq != std::string::npos) {
            std::string k = line.substr(0, eq);
            std::string v = line.substr(eq + 1);
            if (k == "enabled") g_snr.enabled.store(atoi(v.c_str()) != 0);
            else if (k == "label") g_snr.label = v.substr(0, 48);
            else if (k == "freq_khz") {
                double f = atof(v.c_str());
                if (f > 0.0 && f < 2500000.0) g_snr.freq_khz = f;
            }
            else if (k == "bw_hz") g_snr.bw_hz = CLAMP(atoi(v.c_str()), 200, 20000);
            else if (k == "interval_sec") g_snr.interval_sec = CLAMP(atoi(v.c_str()), 10, 3600);
            else if (k == "keep_days") g_snr.keep_days = CLAMP(atoi(v.c_str()), 1, 90);
            else if (k == "location") g_snr.location = v.substr(0, 64);
            else if (k == "lat") {
                saw_lat_field = true;
                if (!v.empty()) { tmp_lat = atof(v.c_str()); got_lat = true; }
            }
            else if (k == "lon") {
                saw_lon_field = true;
                if (!v.empty()) { tmp_lon = atof(v.c_str()); got_lon = true; }
            }
        }
        if (!nl) break;
        p = nl + 1;
    }

    if (saw_lat_field || saw_lon_field) {
        if (got_lat && got_lon && fabs(tmp_lat) <= 90.0 && fabs(tmp_lon) <= 180.0) {
            g_snr.has_latlon = true;
            g_snr.lat = tmp_lat;
            g_snr.lon = tmp_lon;
        } else {
            g_snr.has_latlon = false;
        }
    }

    snr_save_conf_locked();
    if (g_snr.enabled.load()) g_snr.force_sample.store(true);
    return true;
}

void snr_logger_clear() {
    std::lock_guard<std::mutex> lk(g_snr.mtx);
    g_snr.points.clear();
    g_snr.last_ts = 0;
    remove(snr_csv_path().c_str());
}

void snr_logger_sample_now() {
    g_snr.force_sample.store(true);
}

char* snr_logger_alloc_json() {
    std::lock_guard<std::mutex> lk(g_snr.mtx);
    std::string out;
    out.reserve(512 + g_snr.points.size() * 34);
    out += "{\"cfg\":";
    out += snr_build_cfg_json_locked();
    out += ",\"points\":[";
    char row[96];
    for (size_t i = 0; i < g_snr.points.size(); i++) {
        const auto& pt = g_snr.points[i];
        snprintf(row, sizeof(row), "%s[%lld,%.2f,%.2f,%.2f]",
                 i ? "," : "", (long long)pt.ts, pt.snr_db, pt.sig_db, pt.noise_db);
        out += row;
    }
    out += "]}";
    return strdup(out.c_str());
}

char* snr_logger_alloc_csv() {
    std::lock_guard<std::mutex> lk(g_snr.mtx);
    std::string out = "timestamp_utc,epoch_sec,snr_db,sig_db,noise_db\n";
    out.reserve(64 + g_snr.points.size() * 52);
    char row[128];
    for (const auto& pt : g_snr.points) {
        time_t t = (time_t)pt.ts;
        struct tm tm_utc;
        gmtime_r(&t, &tm_utc);
        char tbuf[32];
        strftime(tbuf, sizeof(tbuf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
        snprintf(row, sizeof(row), "%s,%lld,%.2f,%.2f,%.2f\n",
                 tbuf, (long long)pt.ts, pt.snr_db, pt.sig_db, pt.noise_db);
        out += row;
    }
    return strdup(out.c_str());
}
