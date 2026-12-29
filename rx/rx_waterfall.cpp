/*
--------------------------------------------------------------------------------
This library is free software; you can redistribute it and/or
modify it under the terms of the GNU Library General Public
License as published by the Free Software Foundation; either
version 2 of the License, or (at your option) any later version.
This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Library General Public License for more details.
You should have received a copy of the GNU Library General Public
License along with this library; if not, write to the
Free Software Foundation, Inc., 51 Franklin St, Fifth Floor,
Boston, MA  02110-1301, USA.
--------------------------------------------------------------------------------
*/

// Copyright (c) 2014 John Seamons, ZL4VO/KF6VO
// 24.483 z7 in&out

#include "types.h"
#include "config.h"
#include "kiwi.h"
#include "clk.h"
#include "misc.h"
#include "nbuf.h"
#include "web.h"
#include "coroutines.h"
#include "debug.h"
#include "data_pump.h"
#include "cfg.h"
#include "datatypes.h"
#include "ext_int.h"
#include "rx_noise.h"
#include "noiseproc.h"
#include "dx.h"
#include "non_block.h"
#include "noise_blank.h"
#include "str.h"
#include "mem.h"
#include "rx_waterfall.h"
#include "rx_util.h"
#include "options.h"
#include "peri.h"

#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sched.h>
#include <math.h>
#include <stdlib.h>
#include <fftw3.h>
#include <mutex>

//#define WF_INFO
//#define TR_WF_CMDS
#define SM_WF_DEBUG false
//#define WF_SPEC_INV_DEBUG

//#define SHOW_MAX_MIN_IQ
//#define SHOW_MAX_MIN_PWR
//#define SHOW_MAX_MIN_DB

#define MAX_FFT_USED MAX(WF_C_NFFT / WF_USING_HALF_FFT, WF_WIDTH)

#define MAX_START(z) ((WF_WIDTH << MAX_ZOOM) - (WF_WIDTH << (MAX_ZOOM - z)))

#define WF_NSPEEDS 5
static const int wf_fps[] = { WF_SPEED_OFF, WF_SPEED_1FPS, WF_SPEED_SLOW, WF_SPEED_MED, WF_SPEED_FAST };

// Allow full z0..z14 even with wf_share: high zooms (z11..z14) are served from the user's
// dedicated audio-DDC IQ ring buffer without contending for the 4 hardware FPGA WF channels.
#define MAX_ZOOM 14

static const char* interp_s[] = { "max", "min", "last", "drop", "cma" };

static wf_shmem_t wf_shmem;
wf_shmem_t* wf_shmem_p = &wf_shmem;

// Shared per-(zoom, offset, window, cic) spectrum cache so multiple users viewing the same
// span (e.g. z0 full-HF overview or popular amateur bands) share a single FPGA capture + FFT.
#define WF_CACHE_SLOTS 16
struct wf_cache_entry_t {
    bool valid;
    int zoom;
    u64_t i_offset;
    u4_t decim;
    int window_func;
    bool cic_comp;
    bool spectral_inversion;
    int fft_used_limit;
    u4_t stamp_ms;
    float pwr[MAX_FFT_USED];
};
static wf_cache_entry_t wf_cache[WF_CACHE_SLOTS];
static std::mutex wf_cache_mtx;
static u4_t wf_cache_next_evict = 0;

static bool wf_cache_lookup(const wf_inst_t* wf, bool spectral_inversion, float* dst_pwr, int limit) {
    if (limit <= 0 || limit > MAX_FFT_USED) return false;
    const u4_t now = timer_ms();
    const u4_t ttl_ms = (wf->zoom <= 6) ? 38U : 65U;
    std::lock_guard<std::mutex> lk(wf_cache_mtx);
    for (int s = 0; s < WF_CACHE_SLOTS; s++) {
        const wf_cache_entry_t& e = wf_cache[s];
        if (!e.valid) continue;
        if (e.zoom == wf->zoom &&
            e.i_offset == wf->i_offset &&
            e.decim == wf->decim &&
            e.window_func == wf->window_func &&
            e.cic_comp == wf->cic_comp &&
            e.spectral_inversion == spectral_inversion &&
            e.fft_used_limit >= limit &&
            (u4_t)(now - e.stamp_ms) <= ttl_ms) {
            memcpy(dst_pwr, e.pwr, (size_t)limit * sizeof(float));
            return true;
        }
    }
    return false;
}

static void wf_cache_store(const wf_inst_t* wf, bool spectral_inversion, const float* src_pwr, int limit) {
    if (limit <= 0 || limit > MAX_FFT_USED) return;
    const u4_t now = timer_ms();
    std::lock_guard<std::mutex> lk(wf_cache_mtx);
    int slot = -1;
    for (int s = 0; s < WF_CACHE_SLOTS; s++) {
        wf_cache_entry_t& e = wf_cache[s];
        if (e.valid &&
            e.zoom == wf->zoom &&
            e.i_offset == wf->i_offset &&
            e.decim == wf->decim &&
            e.window_func == wf->window_func &&
            e.cic_comp == wf->cic_comp &&
            e.spectral_inversion == spectral_inversion) {
            slot = s;
            break;
        }
        if (!e.valid && slot < 0) slot = s;
    }
    if (slot < 0) {
        slot = (int)(wf_cache_next_evict % WF_CACHE_SLOTS);
        wf_cache_next_evict++;
    }
    wf_cache_entry_t& dst = wf_cache[slot];
    dst.valid = true;
    dst.zoom = wf->zoom;
    dst.i_offset = wf->i_offset;
    dst.decim = wf->decim;
    dst.window_func = wf->window_func;
    dst.cic_comp = wf->cic_comp;
    dst.spectral_inversion = spectral_inversion;
    dst.fft_used_limit = limit;
    dst.stamp_ms = now;
    memcpy(dst.pwr, src_pwr, (size_t)limit * sizeof(float));
}

// FIXME: doesn't work yet because currently no way to use SPI from LINUX_CHILD_PROCESS()
//#define WF_IPC_SAMPLE_WF

#define WFSleepReasonMsec(r, t) TaskSleepReasonMsec(r, t)
#define WFSleepReasonUsec(r, t) TaskSleepReasonUsec(r, t)
#define WFNextTask(r)           NextTask(r)

#define WF_OUT_HDR ((int)(sizeof(wf_pkt_t) - sizeof(out->un)))
#define WF_OUT_NOM ((int)(WF_OUT_HDR + sizeof(out->un.buf)))

// if entries here are ordered by wf_cmd_key_e then the reverse lookup (str_hash_t *)->hashes[key].name
// will work as a debugging aid
static str_hashes_t wf_cmd_hashes[] = {
    { "~~~~~~~~~", STR_HASH_MISS },
    { "SET zoom=", CMD_SET_ZOOM },
    { "SET maxdb", CMD_SET_MAX_MIN_DB },
    { "SET cmap=", CMD_SET_CMAP },
    { "SET aper=", CMD_SET_APER },
    { "SET band=", CMD_SET_BAND },
    { "SET scale", CMD_SET_SCALE },
    { "SET wf_sp", CMD_SET_WF_SPEED },
    { "SET send_", CMD_SEND_DB },
    { "SET ext_b", CMD_EXT_BLUR },
    { "SET inter", CMD_INTERPOLATE },
    { "SET windo", CMD_WF_WINDOW_FUNC },
    { 0 }
};

static void sample_wf(int rx_chan);
static void compute_frame(int rx_chan, const float* cached_pwr);
static bool try_sample_wf_from_audio_iq(int rx_chan);

static str_hash_t wf_cmd_hash;

void c2s_waterfall_init() {
    int i;

    wf_cmd_hash.max_hash_len = 9;
    str_hash_init("wf", &wf_cmd_hash, wf_cmd_hashes);

    // do these here, rather than the beginning of c2s_waterfall(), because they take too long
    // and cause the data pump to overrun
    fft_t* fft = &WF_SHMEM->fft_inst[0];
    WF_SHMEM->hw_dft_plan = fftwf_plan_dft_1d(WF_C_NSAMPS, fft->hw_c_samps, fft->hw_fft, FFTW_FORWARD, FFTW_MEASURE);
    WF_SHMEM->aud_wf_plan = fftwf_plan_dft_1d(WF_AUD_NFFT, fft->hw_c_samps, fft->hw_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    for (i = 0; i < WF_AUD_NFFT; i++) {
        const float u = (K_2PI * (float)i) / (float)(WF_AUD_NFFT - 1);
        WF_SHMEM->aud_window[i] = 0.35875f - 0.48829f * cosf(u) + 0.14128f * cosf(2.0f * u) - 0.01168f * cosf(3.0f * u);
    }

    const float adc_scale_decim = powf(2, -16); // gives +/- 0.5 float samples
// const float adc_scale_decim = powf(2, -15);		// gives +/- 1.0 float samples

// window functions (adc_scale is folded in here since it's constant)

//#define WINDOW_GAIN		2.0
#define WINDOW_GAIN 1.0

    for (int winf = 0; winf < N_WF_WINF; winf++) {
        float* window = WF_SHMEM->window_function[winf];

        for (i = 0; i < WF_C_NSAMPS; i++) {
            window[i] = adc_scale_decim * WINDOW_GAIN;

            switch (winf) {

            case WINF_WF_HANNING:
                window[i] *= (0.5 - 0.5 * cos((K_2PI * i) / (float)(WF_C_NSAMPS - 1)));
                break;

            case WINF_WF_HAMMING:
                window[i] *= (0.54 - 0.46 * cos((K_2PI * i) / (float)(WF_C_NSAMPS - 1)));
                break;

            case WINF_WF_BLACKMAN_HARRIS:
                window[i] *= (0.35875 - 0.48829 * cos((K_2PI * i) / (float)(WF_C_NSAMPS - 1)) + 0.14128 * cos((2.0 * K_2PI * i) / (float)(WF_C_NSAMPS - 1)) - 0.01168 * cos((3.0 * K_2PI * i) / (float)(WF_C_NSAMPS - 1)));
                break;

            case WINF_WF_NONE:
            default:
                break;
            }
        }
    }

    // compensates for small droop at top end of waterfall/spectrum display
    // real_printf("WF CIC_comp:\n");
    for (i = 0; i < WF_C_NSAMPS; i++) {

        // CIC compensating filter
        const TYPEREAL f = fabs(fmod(TYPEREAL(i) / WF_C_NSAMPS + 0.5f, 1.0f) - 0.5f);
        const TYPEREAL p1 = -1.3137f;
        const TYPEREAL p2 = 44.8742f;
        const TYPEREAL sincf = f ? MSIN(f * K_PI) / (f * K_PI) : 1.0f;
        float cic_comp = pow(sincf, -5) + p1 * exp(p2 * (f - 0.5f));
        WF_SHMEM->CIC_comp[i] = 0.5 + cic_comp / 2.0; // scaling value is empirical
        // real_printf("[%.3f %.3f] ", cic_comp, WF_SHMEM->CIC_comp[i]);
    }
    // real_printf("\n\n");

    assert(WF_C_NSAMPS == WF_C_NFFT);
    assert(WF_C_NSAMPS <= 8192); // hardware sample buffer length limitation
}

void c2s_waterfall_compression(int rx_chan, bool compression) {
    // printf("WF%d: compression=%d\n", rx_chan, compression);
    WF_SHMEM->wf_inst[rx_chan].compression = compression;
}

void c2s_waterfall_no_sync(int rx_chan, bool no_sync) {
    // printf("WF%d: no_sync=%d\n", rx_chan, no_sync);
    WF_SHMEM->wf_inst[rx_chan].no_sync = no_sync;
}

#define CMD_ZOOM  0x01
#define CMD_START 0x02
#define CMD_DB    0x04
#define CMD_SPEED 0x08
#define CMD_ALL   (CMD_ZOOM | CMD_START | CMD_DB | CMD_SPEED)


CNoiseProc m_NoiseProc_wf[MAX_RX_CHANS];


void c2s_waterfall_setup(void* param) {
    conn_t* conn = (conn_t*)param;
    int rx_chan = conn->rx_channel;


    send_msg(conn, SM_WF_DEBUG, "MSG freq_offset=%.3f", freq_offset_kHz);
    send_msg(conn, SM_WF_DEBUG, "MSG center_freq=%d bandwidth=%d adc_clk_nom=%.0f", (int)ui_srate / 2, (int)ui_srate, ADC_CLOCK_NOM);
    send_msg(conn, SM_WF_DEBUG, "MSG kiwi_up=1 rx_chan=%d", rx_chan); // rx_chan needed by extint_send_extlist() on js side
    extint_send_extlist(conn);

    // If not wanting a wf (!conn->isWF_conn) send wf_chans=0 to force audio FFT to be used.
    // But need to send actual value via wf_chans_real for use elsewhere.
    send_msg(conn, SM_WF_DEBUG, "MSG wf_fft_size=%d wf_fps=%d wf_fps_max=%d zoom_max=%d rx_chans=%d wf_chans=%d wf_chans_real=%d wf_cal=%d wf_setup",
             WF_WIDTH, WF_SPEED_FAST, WF_SPEED_MAX, MAX_ZOOM, rx_chans, conn->isWF_conn ? wf_chans : 0, wf_chans, waterfall_cal);

    dx_last_community_download();
}

void c2s_waterfall(void* param) {
    conn_t* conn = (conn_t*)param;
    conn->wf_cmd_recv_ok = false;
    rx_common_init(conn);
    int rx_chan = conn->rx_channel;
    wf_inst_t* wf;
    int i, j, n;
    // float adc_scale_samps = powf(2, -ADC_BITS);

    bool new_map = false, new_scale_mask = false;
    bool spectral_inversion = kiwi.spectral_inversion;
    int zoom = -1, _zoom, _speed, cmap, aper, algo;
#if 0
    // used only by the disabled CMD_SET_BAND/CMD_SET_SCALE handlers below
    int wband = -1, _wband, scale = 1, _scale;
#endif
    double start = -1.0, _start = 0.0, cf = 0.0;
    float aper_param;
    float samp_wait_us;
    double off_freq, off_freq_inv;
    double HZperStart = (double)ui_srate / (double)(WF_WIDTH << MAX_ZOOM);
    u64_t i_offset;
#ifdef TR_WF_CMDS
    int tr_cmds = 0;
#endif
    u4_t cmd_recv = 0;
    double adc_clock_corrected = 0;
    u4_t cfg_update_seq = 0;
    u4_t dx_update_seq = 0;
    int wf_cal = waterfall_cal;

    wf = &WF_SHMEM->wf_inst[rx_chan];
    memset(wf, 0, sizeof(wf_inst_t));
    wf->conn = conn;
    wf->rx_chan = rx_chan;
    wf->compression = true;
    wf->interp = WF_DROP;
    wf->cic_comp = true;
    wf->isWF = (rx_chan < wf_chans && conn->isWF_conn);
    wf->isFFT = !wf->isWF;
    wf->mark = timer_ms();
    wf->prev_start = wf->prev_zoom = -1;
    wf->snd = &snd_inst[rx_chan];

    wf->check_overlapped_sampling = true;
    memcpy(wf->out.id4, "W/F ", sizeof(wf->out.id4));

#define WF_IQ_T 4
    assert(sizeof(iq_t) == WF_IQ_T);

    // clprintf(conn, "WF INIT conn: %p mc: %p %s:%d %s\n",
    //	conn, conn->mc, conn->remote_ip, conn->remote_port, conn->mc->uri);

#if 0
        if (strcmp(conn->remote_ip, "") == 0)
            cprintf(conn, "WF INIT conn: %p mc: %p %s:%d %s\n",
                conn, conn->mc, conn->remote_ip, conn->remote_port, conn->mc->uri);
#endif

    // evWFC(EC_DUMP, EV_WF, 10000, "WF", "DUMP 10 SEC");

    nbuf_t* nb = NULL;

    while (TRUE) {

        // admin spectral inversion setting changed
        if (spectral_inversion != kiwi.spectral_inversion) {
            new_map = wf->new_map = wf->new_map2 = TRUE;
            spectral_inversion = kiwi.spectral_inversion;
        }

        // reload freq NCO if adc clock has been corrected
        // reload freq NCO if spectral inversion changed
        if (start >= 0 && zoom != -1 && (adc_clock_corrected != conn->adc_clock_corrected || new_map)) {
            adc_clock_corrected = conn->adc_clock_corrected;
            off_freq = start * HZperStart;
            off_freq_inv = ((float)MAX_START(zoom) - start) * HZperStart;
            i_offset = (u64_t)(s64_t)((spectral_inversion ? off_freq_inv : off_freq) / conn->adc_clock_corrected * pow(2, 48));
            if (wf->isWF) {
                wf->i_offset = i_offset;

                if (!kiwi.wf_share)
                    fpga_wf_param(rx_chan, wf->decim, wf->i_offset);
            }
            // printf("WF%d freq updated due to ADC clock correction\n", rx_chan);
        }

        if (nb) web_to_app_done(conn, nb);
        n = web_to_app(conn, &nb);

        if (n) {
            char* cmd = nb->buf;
            cmd[n] = 0; // okay to do this -- see nbuf.c:nbuf_allocq()

            TaskStat(TSTAT_INCR | TSTAT_ZERO, 0, "cmd");

#if 0
                if (strcmp(conn->remote_ip, "") == 0 /* && strcmp(cmd, "SET keepalive") != 0 */)
                    cprintf(conn, "WF <%s> cmd_recv 0x%x/0x%x\n", cmd, cmd_recv, CMD_ALL);
#endif

            // SECURITY: this must be first for auth check
            if (rx_common_cmd(STREAM_WATERFALL, conn, cmd)) {
#ifdef TR_WF_CMDS
                if (tr_cmds++ < 32)
                    clprintf(conn, "WF #%02d <%s> cmd_recv 0x%x/0x%x\n", tr_cmds, cmd, cmd_recv, CMD_ALL);
#endif
                continue;
            }

#ifdef TR_WF_CMDS
            if (tr_cmds++ < 32) {
                clprintf(conn, "WF #%02d <%s> cmd_recv 0x%x/0x%x\n", tr_cmds, cmd, cmd_recv, CMD_ALL);
            }
            else {
                // cprintf(conn, "WF <%s> cmd_recv 0x%x/0x%x\n", cmd, cmd_recv, CMD_ALL);
            }
#endif

            u2_t key = str_hash_lookup(&wf_cmd_hash, cmd);
            bool did_cmd = false;

            if (conn->ext_cmd != NULL)
                conn->ext_cmd(key, cmd, rx_chan);

            switch (key) {

            case CMD_SET_ZOOM: {
                bool zoom_start_chg = false;
                if (kiwi_str_begins_with(cmd, "SET zoom=")) {
                    did_cmd = true;
                    if (sscanf(cmd, "SET zoom=%d start=%lf", &_zoom, &_start) == 2) {
                        // cprintf(conn, "WF: zoom=%d/%d start=%.3f(%.1f)\n", _zoom, zoom, _start, _start * HZperStart / kHz);
                        _zoom = CLAMP(_zoom, WF_ZOOM_MIN, MAX_ZOOM);
                        double halfSpan_Hz = ((double)ui_srate / (double)(1 << _zoom)) / 2.0;
                        cf = (_start * HZperStart) + halfSpan_Hz;
#ifdef OPTION_HONEY_POT
                        cprintf(conn, "HONEY_POT W/F cf=%.3f\n", cf / kHz);
#endif
                        zoom_start_chg = true;
                    }
                    else if (sscanf(cmd, "SET zoom=%d cf=%lf", &_zoom, &cf) == 2) {
                        _zoom = CLAMP(_zoom, WF_ZOOM_MIN, MAX_ZOOM);
                        double halfSpan_Hz = ((double)ui_srate / (double)(1 << _zoom)) / 2.0;
                        cf *= kHz;
                        _start = (cf - halfSpan_Hz) / HZperStart;
                        // cprintf(conn, "WF: zoom=%d cf=%.3f start=%.3f halfSpan=%.3f\n", _zoom, cf/kHz, _start * HZperStart / kHz, halfSpan_Hz/kHz);
                        zoom_start_chg = true;
                    }
                }

                if (zoom_start_chg) {
                    conn->freqHz = cf; // for logging purposes

                    // changing waterfall resets inactivity timer
                    conn_t* csnd = conn_other(conn, STREAM_SOUND);
                    if (csnd) csnd->last_tune_time = timer_sec();

                    if (zoom != _zoom) {
                        zoom = _zoom;

#define CIC1_DECIM 0x0001
#define CIC2_DECIM 0x0100
                        u2_t decim, r1;

                        // NB: because we only use half of the FFT with CIC can zoom one level less
                        int zm1 = (WF_USING_HALF_CIC == 2) ? (zoom ? (zoom - 1) : 0) : zoom;

                        // currently 15-levels of zoom: z0-z14, MAX_ZOOM == 14
                        if (zm1 == 0) {
                            // z0-1: R = 1,1
                            r1 = 0;
                        }
                        else {
                            // z2-14: R = 2,4,8,16,32,64,128,256,512,1k,2k,4k,8k for MAX_ZOOM = 14
                            r1 = zm1;
                        }

                        // hardware limitation
                        assert(r1 >= 0 && r1 <= 15);
                        decim = CIC1_DECIM << r1;

                        samp_wait_us = WF_C_NSAMPS * (1 << zm1) / conn->adc_clock_corrected * 1000000.0;
                        wf->samp_wait_us = (int)ceilf(samp_wait_us);
#ifdef WF_INFO
                        if (!bg) cprintf(conn, "---- WF%d Z%d zm1 %d/%d R%04x samp_wait_us %.1f %d\n",
                                         rx_chan, zoom, zm1, 1 << zm1, decim, samp_wait_us);
#endif

                        new_map = wf->new_map = wf->new_map2 = TRUE;

                        if (wf->nb_enable[NB_BLANKER] && wf->nb_enable[NB_WF]) wf->nb_param_change[NB_BLANKER] = true;

                        // when zoom changes reevaluate if overlapped sampling might be needed
                        wf->check_overlapped_sampling = true;

                        if (wf->isWF) {
                            wf->decim = decim;

                            if (!kiwi.wf_share)
                                fpga_wf_param(rx_chan, wf->decim, wf->i_offset);
                        }

                        // We've seen cases where the wf connects, but the sound never does.
                        // So have to check for conn->other being valid.
                        conn_t* csnd = conn_other(conn, STREAM_SOUND);
                        if (csnd) {
                            csnd->zoom = zoom; // set in the AUDIO conn
                        }
                        conn->zoom = zoom; // for logging purposes

                        // jksd
                        // printf("ZOOM z=%d ->z=%d\n", zoom, wf->zoom);
                        // wf->prev_zoom = (wf->zoom == -1)? zoom : wf->zoom;
                        wf->zoom = zoom;
                        cmd_recv |= CMD_ZOOM;
                    }

                    start = _start;
                    // cprintf(conn, "WF: START %.0f ", start);
                    int maxstart = MAX_START(zoom);
                    start = CLAMP(start, 0, maxstart);

                    // printf(" CLAMPED %.0f %.3f\n", start, start * HZperStart / kHz);

                    off_freq = start * HZperStart;
                    off_freq_inv = ((float)maxstart - start) * HZperStart;

                    i_offset = (u64_t)(s64_t)((spectral_inversion ? off_freq_inv : off_freq) / conn->adc_clock_corrected * pow(2, 48));

#ifdef WF_INFO
                    if (!bg) cprintf(conn, "WF z%d OFFSET %.3f kHz i_offset 0x%012llx\n",
                                     zoom, off_freq / kHz, i_offset);
#endif

                    if (wf->isWF) {
                        wf->i_offset = i_offset;

                        if (!kiwi.wf_share)
                            fpga_wf_param(rx_chan, wf->decim, wf->i_offset);
                    }
                    // jksd
                    // printf("START s=%d ->s=%d\n", start, wf->start);
                    // wf->prev_start = (wf->start == -1)? start : wf->start;
                    wf->start = start;
                    new_scale_mask = true;
                    cmd_recv |= CMD_START;

                    send_msg(conn, SM_NO_DEBUG, "MSG zoom=%d start=%d", zoom, (u4_t)start);
                    // printf("waterfall: send zoom %d start %d\n", zoom, u_start);
                    // jksd
                    // wf->flush_wf_pipe = 6;
                    // printf("flush_wf_pipe %d\n", debug_v);
                    // wf->flush_wf_pipe = debug_v;

                    // this also catches "start=" changes from panning
                    if (wf->aper == AUTO) {
                        wf->avg_clear = 1;
                        wf->need_autoscale++;
                    }
                }
                break;
            }

            case CMD_SET_MAX_MIN_DB:
                i = sscanf(cmd, "SET maxdb=%d mindb=%d", &wf->maxdb, &wf->mindb);
                if (i == 2) {
                    did_cmd = true;
#ifdef WF_INFO
                    printf("waterfall: maxdb=%d mindb=%d\n", wf->maxdb, wf->mindb);
#endif
                    cmd_recv |= CMD_DB;
                }
                break;

            case CMD_SET_CMAP:
                if (sscanf(cmd, "SET cmap=%d", &cmap) == 1) {
                    // waterfall_cmap(conn, wf, cmap);
                    did_cmd = true;
                }
                break;

            case CMD_SET_APER:
                if (sscanf(cmd, "SET aper=%d algo=%d param=%f", &aper, &algo, &aper_param) == 3) {
#ifdef WF_INFO
                    printf("### WF n/d/s=%d/%d/%d aper=%d algo=%d param=%f\n",
                           wf->need_autoscale, wf->done_autoscale, wf->sent_autoscale, aper, algo, aper_param);
#endif
                    wf->aper = aper;
                    wf->aper_algo = algo;
                    if (aper == AUTO) {
                        wf->aper_param = aper_param;
                        wf->avg_clear = 1;
                        wf->need_autoscale++;
                    }
                    did_cmd = true;
                }
                break;

            case CMD_INTERPOLATE:
                int interp;
                if (sscanf(cmd, "SET interp=%d", &interp) == 1) {
                    wf->interp = (wf_interp_t) interp;
                    if (interp >= WF_CIC_COMP) {
                        wf->cic_comp = true;
                        wf->interp = (wf_interp_t) (interp - WF_CIC_COMP);
                    }
                    else {
                        wf->cic_comp = false;
                    }
                    if (wf->interp < 0 || wf->interp > WF_CMA) wf->interp = WF_MAX;
                    cprintf(conn, "WF interp=%d(%s) cic_comp=%d\n", wf->interp, interp_s[wf->interp], wf->cic_comp);
                    did_cmd = true;
                }
                break;

            case CMD_WF_WINDOW_FUNC:
                if (sscanf(cmd, "SET window_func=%d", &i) == 1) {
                    if (i < 0 || i >= N_WF_WINF) i = 0;
                    wf->window_func = i;
                    cprintf(conn, "WF window_func=%d\n", wf->window_func);
                    did_cmd = true;
                }
                break;

#if 0
            // not currently used
            case CMD_SET_BAND:
                i = sscanf(cmd, "SET band=%d", &_wband);
                if (i == 1) {
                    did_cmd = true;
                    //printf("waterfall: band=%d\n", _wband);
                    if (wband != _wband) {
                        wband = _wband;
                        //printf("waterfall: BAND %d\n", wband);
                    }
                }
                break;

            // not currently used
            case CMD_SET_SCALE:
                i = sscanf(cmd, "SET scale=%d", &_scale);
                if (i == 1) {
                    did_cmd = true;
                    //printf("waterfall: scale=%d\n", _scale);
                    if (scale != _scale) {
                        scale = _scale;
                        //printf("waterfall: SCALE %d\n", scale);
                    }
                }
                break;
#endif

            case CMD_SET_WF_SPEED:
                i = sscanf(cmd, "SET wf_speed=%d", &_speed);
                if (i == 1) {
                    did_cmd = true;
                    // printf("WF wf_speed=%d\n", _speed);
                    if (_speed == -1) _speed = WF_NSPEEDS - 1;
                    if (_speed >= 0 && _speed < WF_NSPEEDS)
                        wf->speed = _speed;
                    send_msg(conn, SM_NO_DEBUG, "MSG wf_fps=%d", wf_fps[wf->speed]);
                    cmd_recv |= CMD_SPEED;
                }
                break;

            case CMD_SEND_DB:
                i = sscanf(cmd, "SET send_dB=%d", &wf->send_dB);
                if (i == 1) {
                    did_cmd = true;
                    // cprintf(conn, "WF send_dB=%d\n", wf->send_dB);
                }
                break;

            // FIXME: keep these from happening in the first place?
            case CMD_EXT_BLUR:
                int ch;
                i = sscanf(cmd, "SET ext_blur=%d", &ch);
                if (i == 1) {
                    did_cmd = true;
                }
                break;

            default:
                if (conn->mc != NULL)
                    cprintf(conn, "#### WF key=%d DEFAULT CASE <%s>\n", key, cmd);
                did_cmd = true; // force skip
                break;

            } // switch

            if (did_cmd) continue;

            if (conn->mc != NULL) {
                cprintf(conn, "#### WF hash=0x%04x key=%d \"%s\"\n", wf_cmd_hash.cur_hash, key, cmd);
                cprintf(conn, "WF BAD PARAMS: sl=%d %d|%d|%d [%s] ip=%s ####################################\n",
                        strlen(cmd), cmd[0], cmd[1], cmd[2], cmd, conn->remote_ip);
                conn->unknown_cmd_recvd++;
            }

            continue; // keep checking until no cmds in queue
        }

        check(nb == NULL);

        if (conn->stop_data) {
            // clprintf(conn, "WF stop_data rx_server_remove()\n");
            rx_enable(rx_chan, RX_CHAN_FREE);
            rx_server_remove(conn);
            panic("shouldn't return");
        }

        // no keep-alive seen for a while or the bug where the initial cmds are not received and the connection hangs open
        // and locks-up a receiver channel
        conn->keep_alive = timer_sec() - conn->keepalive_time;
        bool keepalive_expired = (conn->keep_alive > KEEPALIVE_SEC);
        bool connection_hang = (conn->keepalive_count > 4 && cmd_recv != CMD_ALL);
        if (keepalive_expired || connection_hang || conn->kick) {
            // if (keepalive_expired) clprintf(conn, "WF KEEP-ALIVE EXPIRED\n");
            // if (connection_hang) clprintf(conn, "WF CONNECTION HANG\n");
            // if (conn->kick) clprintf(conn, "WF KICK\n");

            // Ask sound task to stop (must not do while, for example, holding a lock).
            // We've seen cases where the sound connects, then times out. But the wf has never connected.
            // So have to check for conn->other being valid.
            conn_t* csnd = conn_other(conn, STREAM_SOUND);
            if (csnd) {
                csnd->stop_data = TRUE;
            }
            else {
                rx_enable(rx_chan, RX_CHAN_FREE); // there is no SND, so free rx_chan[] now
            }

            // clprintf(conn, "WF rx_server_remove()\n");
            rx_server_remove(conn);
            panic("shouldn't return");
        }

        // FIXME: until we figure out if no WF cmds are needed when no wf is present just occasionally wake up and check
        if (rx_chan >= wf_num) {
            TaskSleepMsec(500);
            continue;
        }

        // handle LOG_ARRIVED and missing ident for WF-only connections
        if (conn->isMaster && !conn->arrived && (conn->ident || ((cmd_recv & CMD_SET_ZOOM) && timer_sec() > (conn->arrival + 15)))) {
            if (!conn->ident)
                kiwi_str_redup(&conn->ident_user, "user", (char*)"(no identity)");
            rx_loguser(conn, LOG_ARRIVED);
            conn->arrived = TRUE;
        }

        // Don't process any waterfall data until we've received all necessary commands.
        // Also, stop waterfall if speed is zero.
        if (cmd_recv != CMD_ALL || wf->speed == WF_SPEED_OFF) {
            TaskSleepMsec(100);
            continue;
        }

        if (!conn->wf_cmd_recv_ok) {
#ifdef TR_WF_CMDS
            clprintf(conn, "WF cmd_recv ALL 0x%x/0x%x\n", cmd_recv, CMD_ALL);
#endif
            conn->wf_cmd_recv_ok = true;
        }

        if (wf->isFFT) {
            TaskSleepMsec(250);
            continue;
        }

        wf->fft_used = WF_C_NFFT / WF_USING_HALF_FFT; // the result is contained in the first half of a complex FFT

        // if any CIC is used (z != 0) only look at half of it to avoid the aliased images
        if (zoom != 0) wf->fft_used /= WF_USING_HALF_CIC;

        float span = conn->adc_clock_corrected / 2 / (1 << zoom);
        float disp_fs = ui_srate / (1 << zoom);

        // NB: plot_width can be greater than WF_WIDTH because it relative to the ratio of the
        // (adc_clock_corrected/2) / ui_srate, which can be > 1 (hence plot_width_clamped).
        // All this is necessary because we might be displaying less than what adc_clock_corrected/2 implies because
        // of using third-party obtained frequency scale images in our UI (this is not currently an issue).
        wf->plot_width = WF_WIDTH * span / disp_fs;
        wf->plot_width_clamped = (wf->plot_width > WF_WIDTH) ? WF_WIDTH : wf->plot_width;

        if (new_map) {
            assert(wf->fft_used <= MAX_FFT_USED);

            wf->fft_used_limit = 0;

            if (wf->fft_used >= wf->plot_width) {
                // FFT >= plot

#ifdef WF_SPEC_INV_DEBUG
                real_printf("$INV NORMAL_SAMPLE SETUP %s z%d fft_used %d plot_width %d\n",
                            spectral_inversion ? "REV" : "NORM", zoom, wf->fft_used, wf->plot_width);
#endif
                for (i = 0; i < wf->fft_used; i++) {
                    j = wf->plot_width * i / wf->fft_used;
                    if (spectral_inversion)
                        j = (j < WF_WIDTH) ? (WF_WIDTH - 1 - j) : -1;
                    wf->fft2wf_map[i] = j;
#ifdef WF_SPEC_INV_DEBUG
                    real_printf("%d|%.2f=%d ", i, (float)i / wf->fft_used, j);
#endif
                }
                // for (i=0; i<wf->fft_used; i++) printf("%d>%d ", i, wf->fft2wf_map[i]);

                // Not like above where fft2wf_map[] can map multiple FFT values per pixel for use
                // in e.g. averaging. Only a single value is needed based on plot width due to
                // the fact this is drop sampling.
                int fft_used_inv = roundf((float)wf->fft_used * (wf->plot_width_clamped - 1) / wf->plot_width);
#ifdef WF_SPEC_INV_DEBUG
                if (wf->interp == WF_DROP)
                    real_printf("$INV DROP_SAMPLE SETUP %s z%d fft_used %d plot_width_clamped %d fft_used_inv %d\n",
                                spectral_inversion ? "REV" : "NORM", zoom, wf->fft_used, wf->plot_width_clamped, fft_used_inv);
#endif
                for (i = 0; i < wf->plot_width_clamped; i++) {
                    j = roundf((float)wf->fft_used * i / wf->plot_width);
                    if (spectral_inversion) j = fft_used_inv - j;
#ifdef WF_SPEC_INV_DEBUG
                    if (wf->interp == WF_DROP)
                        real_printf("%d|%.2f=%d ", i, (float)i / wf->plot_width, j);
#endif
                    wf->drop_sample[i] = j;
                }

#ifdef WF_SPEC_INV_DEBUG
                real_printf("\n\n");
                wf->trigger = true;
#endif
            }
            else {
                // FFT < plot

#ifdef WF_FFT_UNWRAP_NEEDED
#error spectral_inversion
                for (i = 0; i < wf->plot_width_clamped; i++) {
                    int t = wf->fft_used * i / wf->plot_width;
                    if (t >= wf->fft_used / 2)
                        t -= wf->fft_used / 2;
                    else
                        t += wf->fft_used / 2;
                    wf->wf2fft_map[i] = t;
                }
#else
                // no unwrap
                for (i = 0; i < wf->plot_width_clamped; i++) {
                    j = spectral_inversion ? (wf->plot_width - 1 - i) : i;
                    wf->wf2fft_map[i] = wf->fft_used * j / wf->plot_width;
                }
#endif
                // for (i=0; i<wf->plot_width_clamped; i++) printf("%d:%d ", i, wf->wf2fft_map[i]);
            }
            // printf("\n");

#ifdef WF_INFO
            if (!bg)
                cprintf(conn, "WF NEW_MAP z%d i%d cic%d fft_used %d/%d span %.1f disp_fs %.1f plot_width %d/%d FFT %s plot\n",
                        zoom, wf->interp, wf->cic_comp, wf->fft_used, WF_C_NFFT, span / kHz, disp_fs / kHz, wf->plot_width_clamped, wf->plot_width,
                        (wf->plot_width_clamped < wf->fft_used) ? ">=" : "<");
#endif

            // send_msg(conn, SM_NO_DEBUG, "MSG plot_width=%d", wf->plot_width);
            new_map = FALSE;
        }

        // admin requested that all clients get updated cfg (e.g. admin changed dx type menu)
        if (cfg_update_seq != cfg_cfg.update_seq) {
            rx_server_send_config(conn);
            cfg_update_seq = cfg_cfg.update_seq;
        }

        // get client to request updated dx list because admin edited masked list
        // or made any other change to dx label list
        if (dx_update_seq != dx.update_seq) {
            send_msg(conn, false, "MSG request_dx_update");
            dx_update_seq = dx.update_seq;
            new_scale_mask = true;
        }

        // forward admin changes of waterfall cal to client side
        if (waterfall_cal != wf_cal) {
            send_msg(conn, false, "MSG wf_cal=%d", waterfall_cal);
            wf_cal = waterfall_cal;
        }

        if (new_scale_mask) {
            // FIXME: Is this right? Why is this so strange?
            float fft_scale;
            float maxmag = zoom ? wf->fft_used : wf->fft_used / 2;
            // jks
            // fft_scale = 20.0 / (maxmag * maxmag);
            // wf->fft_offset = 0;

            // makes GEN attn 0 dB = 0 dBm
            fft_scale = 5.0 / (maxmag * maxmag);
            wf->fft_offset = zoom ? -0.08 : -0.8;

            // fixes GEN z0/z1+ levels, but breaks regular z0/z1+ noise floor continuity -- why?
            // float maxmag = zoom? wf->fft_used : wf->fft_used/4;
            // fft_scale = (zoom? 2.0 : 5.0) / (maxmag * maxmag);

            // apply masked frequencies
            if (dx.masked_len != 0 && !(conn->other != NULL && conn->other->tlimit_exempt_by_pwd)) {
                for (i = 0; i < wf->plot_width_clamped; i++) {
                    float scale = fft_scale;
                    int f = roundf((wf->start + (i << (MAX_ZOOM - zoom))) * HZperStart);
                    for (j = 0; j < dx.masked_len; j++) {
                        dx_mask_t* dmp = &dx.masked_list[j];
                        if (f >= dmp->masked_lo && f <= dmp->masked_hi) {
                            scale = 0;
                            break;
                        }
                    }
                    wf->fft_scale[i] = scale;
                    wf->fft_scale_div2[i] = scale / 2;
                }
            }
            else {
                for (i = 0; i < wf->plot_width_clamped; i++) {
                    wf->fft_scale[i] = fft_scale;
                    wf->fft_scale_div2[i] = fft_scale / 2;
                }
            }

            new_scale_mask = false;
        }

        sample_wf(rx_chan);
    }
}

static void cleanup_wf(void* arg) {
    int wf_chan = *(int*)arg;
    if (kiwi.wf_share && wf_chan > 0) {
        fpga_free_wf(wf_chan, -1);
    }
}

static void sample_wf(int rx_chan) {
    wf_inst_t* wf = &WF_SHMEM->wf_inst[rx_chan];
    fft_t* fft = &WF_SHMEM->fft_inst[rx_chan];

#ifdef SHOW_MAX_MIN_IQ
    int k;
    static void* IQi_state;
    static void* IQf_state;
    if (wf->new_map2) {
        if (IQi_state != NULL) kiwi_ifree(IQi_state, "wf iq");
        IQi_state = NULL;
        if (IQf_state != NULL) kiwi_ifree(IQf_state, "wf iq");
        IQf_state = NULL;
    }
#endif

    // create waterfall
    assert(wf_fps[wf->speed] != 0);
    int desired = 1000 / wf_fps[wf->speed];

    // desired frame rate greater than what full sampling can deliver, so start overlapped sampling
    if (wf->check_overlapped_sampling && !kiwi.wf_share) {
        wf->check_overlapped_sampling = false;

        if (wf->samp_wait_us / 1000 >= desired / 2) {
            wf->overlapped_sampling = true;

#ifdef WF_INFO
            if (!bg) printf("---- WF%d OLAP z%d samp_wait %d >= %d(2x) desired %d\n",
                            rx_chan, wf->zoom, wf->samp_wait_us, 2 * desired, desired);
#endif

            fpga_reset_wf(rx_chan, true);
        }
        else {
            wf->overlapped_sampling = false;

#ifdef WF_INFO
            if (!bg) printf("---- WF%d NON-OLAP z%d samp_wait %d < %d(2x) desired %d\n",
                            rx_chan, wf->zoom, wf->samp_wait_us, 2 * desired, desired);
#endif
        }
    }

    float* window = WF_SHMEM->window_function[wf->window_func];
    float cached_pwr[MAX_FFT_USED];
    const bool allow_cache = (!wf->nb_enable[NB_CLICK] && !(wf->nb_enable[NB_BLANKER] && wf->nb_enable[NB_WF]));
    const int cache_limit = wf->fft_used_limit ? wf->fft_used_limit : wf->fft_used;
    bool got_frame = false;

    // Fast path #1: High zooms (z11..z14) covered by this user's own continuous audio-DDC IQ stream.
    // Avoids contending for the 4 hardware FPGA waterfall channels and unlocks smooth z12..z14!
    if (try_sample_wf_from_audio_iq(rx_chan)) {
        got_frame = true;
    }

    // Fast path #2: Shared per-(zoom, offset, window, cic) spectrum cache across concurrent users.
    if (!got_frame && allow_cache && wf_cache_lookup(wf, kiwi.spectral_inversion, cached_pwr, cache_limit)) {
        compute_frame(rx_chan, cached_pwr);
        got_frame = true;
    }

    if (!got_frame) {
        {
            int wf_chan = -1;

            if (kiwi.wf_share) {
                pthread_cleanup_push(cleanup_wf, &wf_chan);
                wf_chan = fpga_get_wf(rx_chan);
                pthread_cleanup_pop(0);

                if (!wf->overlapped_sampling) {
                    fpga_wf_param(wf_chan, wf->decim, wf->i_offset);
                    fpga_reset_wf(wf_chan, false);
                }

                fpga_read_wf(wf_chan, fft->sample_data, sizeof(iq_t) * WF_C_NSAMPS);
                fpga_free_wf(wf_chan, rx_chan);
            }
            else if (wf->overlapped_sampling)
            {
                wf_chan = rx_chan;

                int n = WF_C_NSAMPS * ((desired / 2.0) / (wf->samp_wait_us/1000.0)) ; // how many samples we should receive
                for (int i = 0; i + n < WF_C_NSAMPS; i++)
                    fft->sample_data[0 + i] = fft->sample_data[n + i];
                fpga_read_wf(wf_chan, &fft->sample_data[WF_C_NSAMPS - n], sizeof(iq_t) * n);
            }
            else {
                wf_chan = rx_chan;

                fpga_wf_param(wf_chan, wf->decim, wf->i_offset);
                fpga_reset_wf(wf_chan, false);

                fpga_read_wf(wf_chan, fft->sample_data, sizeof(iq_t) * WF_C_NSAMPS);
            }
        }

        for (int i = 0; i < WF_C_NSAMPS; i++) {
            s4_t ii, qq;

            ii = (s4_t)(s2_t)fft->sample_data[i].i;
            qq = (s4_t)(s2_t)fft->sample_data[i].q;

            float fi = ((float)ii) * window[i];
            float fq = ((float)qq) * window[i];

#ifdef SHOW_MAX_MIN_IQ
            print_max_min_stream_i(&IQi_state, P_MAX_MIN_DEMAND, "IQi", k, 2, ii, qq);
            print_max_min_stream_f(&IQf_state, P_MAX_MIN_DEMAND, "IQf", k, 2, (double)fi, (double)fq);
#endif

            fft->hw_c_samps[i][I] = fi;
            fft->hw_c_samps[i][Q] = fq;
        }

#ifdef EV_MEAS_WF
        static int wf_cnt;
        evWFC(EC_EVENT, EV_WF, -1, "WF", evprintf("WF %d: loop done", wf_cnt));
        wf_cnt++;
#endif

        if (wf->nb_enable[NB_CLICK]) {
            u4_t now = timer_sec();
            if (now != wf->last_noise_pulse) {
                wf->last_noise_pulse = now;
                TYPEREAL pulse = wf->nb_param[NB_CLICK][NB_PULSE_GAIN] * 0.49;
                for (int i = 0; i < wf->nb_param[NB_CLICK][NB_PULSE_SAMPLES]; i++) {
                    fft->hw_c_samps[i][I] = pulse;
                    fft->hw_c_samps[i][Q] = 0;
                }
            }
        }

        if (wf->nb_enable[NB_BLANKER] && wf->nb_enable[NB_WF]) {
            if (wf->nb_param_change[NB_BLANKER]) {
                // u4_t srate = round(conn->adc_clock_corrected) / (1 << (zoom+1));
                u4_t srate = WF_C_NSAMPS;
                // printf("NB WF sr=%d usec=%.0f th=%.0f\n", srate, wf->nb_param[NB_BLANKER][0], wf->nb_param[NB_BLANKER][1]);
                m_NoiseProc_wf[rx_chan].SetupBlanker("WF", srate, wf->nb_param[NB_BLANKER]);
                wf->nb_param_change[NB_BLANKER] = false;
                wf->nb_setup = true;
            }

            if (wf->nb_setup)
                m_NoiseProc_wf[rx_chan].ProcessBlankerOneShot(WF_C_NSAMPS, (TYPECPX*)fft->hw_c_samps, (TYPECPX*)fft->hw_c_samps);
        }

        // contents of WF DDC pipeline is uncertain when mix freq or decim just changed
        compute_frame(rx_chan, NULL);
    }

#ifndef WF_IPC_SAMPLE_WF
    if (wf->aper == AUTO && wf->done_autoscale > wf->sent_autoscale) {
        wf->sent_autoscale++;

        if (wf->last_noise != wf->noise || wf->last_signal != wf->signal) {
#ifdef WF_INFO
            printf("### SENT d/s=%d/%d algo=%d %d:%d\n",
                   wf->done_autoscale, wf->sent_autoscale, wf->aper_algo, wf->noise, wf->signal);
#endif
            send_msg(wf->conn, false, "MSG maxdb=%d", wf->signal);
            send_msg(wf->conn, false, "MSG mindb=%d", wf->noise);
            wf->last_noise = wf->noise;
            wf->last_signal = wf->signal;
        }
        else {
#ifdef WF_INFO
            printf("### SAME algo=%d %d:%d\n", wf->aper_algo, wf->noise, wf->signal);
#endif
        }

        if (wf->aper_algo != OFF)
            wf->need_autoscale++; // go again
    }
#endif

    wf_pkt_t* out = &wf->out;
    app_to_web(wf->conn, (char*)out, WF_OUT_HDR + wf->out_bytes);
    waterfall_bytes[rx_chan] += wf->out_bytes;
    waterfall_bytes[rx_chans] += wf->out_bytes; // [rx_chans] is the sum of all waterfalls
    waterfall_frames[rx_chan]++;
    waterfall_frames[rx_chans]++; // [rx_chans] is the sum of all waterfalls
    evWF(EC_EVENT, EV_WF, -1, "WF", "compute_frame: done");

#if 0
            static u4_t last_time[MAX_RX_CHANS];
            u4_t now = timer_ms();
            printf("WF%d: %d %.3fs seq-%d\n", rx_chan, WF_OUT_HDR + wf->out_bytes,
                (float) (now - last_time[rx_chan]) / 1e3, wf->out.seq);
            last_time[rx_chan] = now;
#endif
    //}

    int actual = timer_ms() - wf->mark;
    int delay = desired - actual;
    // printf("%d %d %d\n", delay, actual, desired);

    // full sampling faster than needed by frame rate
    if (desired > actual) {
        evWF(EC_EVENT, EV_WF, -1, "WF", "TaskSleep wait FPS");
        WFSleepReasonMsec("wait frame", delay);
        evWF(EC_EVENT, EV_WF, -1, "WF", "TaskSleep wait FPS done");
    }
    else {
        WFNextTask("loop");
    }
    wf->mark = timer_ms();
}

static void aperture_auto(wf_inst_t* wf, u1_t* bp) {
    int i, rx_chan = wf->rx_chan;
    if (wf->need_autoscale <= wf->done_autoscale) return;
    bool single_shot = (wf->aper_algo == OFF);

    // FIXME: for audio FFT needs to be further limited to just passband
    int start = 0, stop = APER_PWR_LEN, len;
    if (rx_chan >= wf_chans) start = APER_PWR_LEN / 4, stop = (APER_PWR_LEN * 3) / 4; // audioFFT

    if (wf->avg_clear) {
        for (i = start; i < stop; i++)
            wf->avg_pwr[i] = dB_wire_to_dBm(bp[i]);
        wf->report_sec = timer_sec();
        wf->last_noise = wf->last_signal = -1;
        wf->avg_clear = 0;
    }
    else {
        int algo = wf->aper_algo;
        float param = wf->aper_param;

        if (single_shot) {
            algo = MMA;
            param = 8.0;
        }

        switch (algo) {

        case IIR:
            for (i = start; i < stop; i++) {
                float pwr = dB_wire_to_dBm(bp[i]);
                float iir_gain = 1.0 - expf(-param * pwr / 255.0);
                if (iir_gain <= 0.01) iir_gain = 0.01; // enforce minimum decay rate
                wf->avg_pwr[i] += (pwr - wf->avg_pwr[i]) * iir_gain;
            }
            break;

        case MMA:
            for (i = start; i < stop; i++) {
                float pwr = dB_wire_to_dBm(bp[i]);
                wf->avg_pwr[i] = ((wf->avg_pwr[i] * (param - 1)) + pwr) / param;
            }
            break;

        case EMA:
            for (i = start; i < stop; i++) {
                float pwr = dB_wire_to_dBm(bp[i]);
                wf->avg_pwr[i] += (pwr - wf->avg_pwr[i]) / param;
            }
            break;
        }
    }

    u4_t now = timer_sec();
    int delay = single_shot ? 1 : 3;
    if (now < wf->report_sec + delay) return;
    wf->report_sec = now;

    wf->done_autoscale++;

#define RESOLUTION_dB 5
    int band[APER_PWR_LEN];
    len = 0;
    for (i = start; i < stop; i++) {
        int b = ((int)floorf(wf->avg_pwr[i] / RESOLUTION_dB)) * RESOLUTION_dB;
        if (b <= -190) continue; // disregard masked areas
        band[len] = b;
        len++;
    }

    int max_count = 0, max_dBm = -999, min_dBm;
    if (len) {
        qsort(band, len, sizeof(int), qsort_intcomp);
        int last = band[0], same = 0;

        for (i = 0; i <= len; i++) {
            if (i == len || band[i] != last) {
#ifdef WF_INFO
                printf("%4d: %d\n", last, same);
#endif
                if (same > max_count) max_count = same, min_dBm = last;
                if (last > max_dBm) max_dBm = last;
                if (i == len) break;
                same = 1;
                last = band[i];
            }
            else {
                same++;
            }
        }
    }
    else {
        max_dBm = -110;
        min_dBm = -120;
    }

#ifdef WF_INFO
    printf("### APER_AUTO n/d=%d/%d rx%d algo=%d max_count=%d dBm=%d:%d\n",
           wf->need_autoscale, wf->done_autoscale, rx_chan, wf->aper_algo, max_count, min_dBm, max_dBm);
#endif
    if (max_dBm < -80) max_dBm = -80;
    wf->signal = max_dBm; // headroom applied on js side
    wf->noise = min_dBm;
}

static bool try_sample_wf_from_audio_iq(int rx_chan) {
    wf_inst_t* wf = &WF_SHMEM->wf_inst[rx_chan];
    if (wf->zoom < 11) return false;
    if (wf->nb_enable[NB_CLICK] || (wf->nb_enable[NB_BLANKER] && wf->nb_enable[NB_WF])) return false;

    snd_t* s = wf->snd;
    if (!s || s->freq < 0.0) return false;
    if (!rx_channels[rx_chan].data_enabled) return false;
    if (nrx_samps <= 0 || nrx_samps > FASTFIR_OUTBUF_SIZE) return false;

    const double frate = ext_update_get_sample_rateHz(rx_chan);
    if (frate < 1000.0) return false;

    const double hz_per_start = (double)ui_srate / (double)(WF_WIDTH << MAX_ZOOM);
    const double wf_f_lo_hz = (double)wf->start * hz_per_start;
    const double wf_span_hz = (double)ui_srate / (double)(1 << wf->zoom);
    const double wf_f_hi_hz = wf_f_lo_hz + wf_span_hz;
    const double snd_cf_hz = s->freq * kHz;
    const double half_usable = 0.44 * frate;

    if (wf_f_lo_hz < (snd_cf_hz - half_usable) || wf_f_hi_hz > (snd_cf_hz + half_usable)) {
        return false;
    }

    // Read the most recent WF_AUD_NFFT complex samples from rx_dpump[rx_chan].in_samps
    rx_dpump_t* rx = &rx_dpump[rx_chan];
    const int blocks_needed = (WF_AUD_NFFT + nrx_samps - 1) / nrx_samps;
    if (blocks_needed <= 0 || blocks_needed >= (N_DPBUF / 2)) return false;

    const u4_t wr_snap = rx->wr_pos.load(std::memory_order_acquire);
    fft_t* fft = &WF_SHMEM->fft_inst[rx_chan];
    const float* win = WF_SHMEM->aud_window;

    const int total_avail = blocks_needed * nrx_samps;
    int skip = total_avail - WF_AUD_NFFT;
    int dst_idx = 0;

    for (int b = blocks_needed; b > 0 && dst_idx < WF_AUD_NFFT; b--) {
        const u4_t blk = (wr_snap - (u4_t)b) & (N_DPBUF - 1);
        const TYPECPX* src = rx->in_samps[blk];
        int s_idx = skip;
        skip = 0;
        for (; s_idx < nrx_samps && dst_idx < WF_AUD_NFFT; s_idx++, dst_idx++) {
            const float w = win[dst_idx];
            fft->hw_c_samps[dst_idx][I] = (float)src[s_idx].re * w;
            fft->hw_c_samps[dst_idx][Q] = (float)src[s_idx].im * w;
        }
    }

    // Verify writer did not lap our snapshot while copying
    const u4_t wr_after = rx->wr_pos.load(std::memory_order_acquire);
    if (((wr_after - wr_snap) & (N_DPBUF - 1)) >= (u4_t)(N_DPBUF / 2)) {
        return false;
    }

    fftwf_execute_dft(WF_SHMEM->aud_wf_plan, fft->hw_c_samps, fft->hw_fft);

    // Precompute power per FFT bin
    float aud_pwr[WF_AUD_NFFT];
    for (int k = 0; k < WF_AUD_NFFT; k++) {
        const float re = fft->hw_fft[k][I];
        const float im = fft->hw_fft[k][Q];
        aud_pwr[k] = re * re + im * im;
    }

    // Match CuteSDR S-meter full-scale calibration (Blackman-Harris coherent gain = 0.35875)
    const float aud_max = (float)((1 << (CUTESDR_SCALE - 2)) - 1) * (float)WF_AUD_NFFT * 0.35875f;
    const float aud_scale = 1.0f / (aud_max * aud_max);
    const float aud_offset = (float)(S_meter_cal - waterfall_cal);

    wf_pkt_t* out = &wf->out;
    bool use_compression = (wf->compression && wf->zoom != 0);
    u1_t* buf_p = use_compression ? out->un.buf2 : out->un.buf;
    u1_t* bp = buf_p;

    const double bin_per_hz = (double)WF_AUD_NFFT / frate;
    const double step_hz = wf_span_hz / (double)WF_WIDTH;
    const bool inv = kiwi.spectral_inversion;

    for (int i = 0; i < WF_WIDTH; i++) {
        float dB;
        if (wf->fft_scale[i] == 0.0f) {
            dB = -200.0f;
        } else {
            const double f_pix = wf_f_lo_hz + ((double)i + 0.5) * step_hz;
            double rel_hz = f_pix - snd_cf_hz;
            if (inv) rel_hz = -rel_hz;
            const double fbin = rel_hz * bin_per_hz;
            const int b0 = (int)floor(fbin);
            const float frac = (float)(fbin - (double)b0);
            const int k0 = b0 & (WF_AUD_NFFT - 1);
            const int k1 = (b0 + 1) & (WF_AUD_NFFT - 1);
            const float p = aud_pwr[k0] + frac * (aud_pwr[k1] - aud_pwr[k0]);
            dB = 10.0f * log10f_fast(p * aud_scale + 1e-30f) + aud_offset;
        }
        if (dB > 0.0f) dB = 0.0f;
        if (dB < -200.0f) dB = -200.0f;
        dB -= 1.0f;
        *bp++ = (u1_t)(int)dB;
    }

    if (wf->flush_wf_pipe) {
        out->x_bin_server = (wf->prev_start == -1) ? wf->start : wf->prev_start;
        out->flags_x_zoom_server = (wf->prev_zoom == -1) ? wf->zoom : wf->prev_zoom;
        wf->flush_wf_pipe--;
        if (wf->flush_wf_pipe == 0) {
            wf->prev_start = wf->start;
            wf->prev_zoom = wf->zoom;
        }
    } else {
        out->x_bin_server = wf->start;
        out->flags_x_zoom_server = wf->zoom;
    }

    if (wf->aper == AUTO)
        aperture_auto(wf, buf_p);

    ima_adpcm_state_t adpcm_wf;
    if (use_compression) {
        memset(out->un.adpcm_pad, out->un.buf2[0], sizeof(out->un.adpcm_pad));
        memset(&adpcm_wf, 0, sizeof(ima_adpcm_state_t));
        encode_ima_adpcm_u8_e8(out->un.buf, out->un.buf, ADPCM_PAD + WF_WIDTH, &adpcm_wf);
        wf->out_bytes = (ADPCM_PAD + WF_WIDTH) * (int)sizeof(u1_t) / 2;
        out->flags_x_zoom_server |= WF_FLAGS_COMPRESSION;
    } else {
        wf->out_bytes = WF_WIDTH * (int)sizeof(u1_t);
    }

    out->seq = wf->snd_seq;
    return true;
}

static void compute_frame(int rx_chan, const float* cached_pwr) {
    wf_inst_t* wf = &WF_SHMEM->wf_inst[rx_chan];
    int i;
    wf_pkt_t* out = &wf->out;
    float pwr_local[MAX_FFT_USED];
    const float* pwr = cached_pwr ? cached_pwr : pwr_local;
    fft_t* fft = &WF_SHMEM->fft_inst[rx_chan];

    // don't use compression for zoom level zero because of bad interaction
    // of narrow strong carriers with compression algorithm
    bool use_compression = (wf->compression && wf->zoom != 0);

    u1_t* buf_p = use_compression ? out->un.buf2 : out->un.buf;
    u1_t* bp = buf_p;

    if (!wf->fft_used_limit) wf->fft_used_limit = wf->fft_used;

    if (!cached_pwr) {
        evWF(EC_EVENT, EV_WF, -1, "WF", "compute_frame: FFT start");
        fftwf_execute_dft(WF_SHMEM->hw_dft_plan, fft->hw_c_samps, fft->hw_fft);
        evWF(EC_EVENT, EV_WF, -1, "WF", "compute_frame: FFT done");

        // zero-out the DC component in lowest bins (around -90 dBFS)
        // otherwise when scrolling wf it will move but then not continue at the new location
        // Blackman-Harris window DC component is a little wider for z=0
        int bin_dc_offset = (wf->zoom == 0 && wf->window_func == WINF_WF_BLACKMAN_HARRIS) ? 4 : 2;
        for (i = 0; i < bin_dc_offset; i++) pwr_local[i] = 0;

        if (wf->zoom <= 1) { // don't apply compensation when CIC not in use
            for (i = bin_dc_offset; i < wf->fft_used_limit; i++) {
                float re = fft->hw_fft[i][I], im = fft->hw_fft[i][Q];
                pwr_local[i] = re * re + im * im;
            }
        }
        else {
            bool no_cic_comp = (wf->overlapped_sampling || !wf->cic_comp);
            for (i = bin_dc_offset; i < wf->fft_used_limit; i++) {
                float re, im;
                if (no_cic_comp) {
                    re = fft->hw_fft[i][I];
                    im = fft->hw_fft[i][Q];
                }
                else {
                    float comp = WF_SHMEM->CIC_comp[i];
                    re = ((float)fft->hw_fft[i][I]) * comp;
                    im = ((float)fft->hw_fft[i][Q]) * comp;
                }
                pwr_local[i] = re * re + im * im;
            }
        }

        if (!wf->nb_enable[NB_CLICK] && !(wf->nb_enable[NB_BLANKER] && wf->nb_enable[NB_WF])) {
            wf_cache_store(wf, kiwi.spectral_inversion, pwr_local, wf->fft_used_limit);
        }
    }

    // fixme proper power-law scaling..

    // from the tutorials at http://www.fourier-series.com/fourierseries2/flash_programs/DFT_windows/index.html
    // recall:
    // pwr = mag*mag
    // pwr = i*i + q*q
    // mag = sqrt(i*i + q*q) = sqrt(pwr)
    // pwr = mag*mag = i*i + q*q
    // pwr(dB) = 10 * log10(pwr)		i.e. no sqrt() needed
    // mag[amp](dB) = 20 * log10(mag[ampl])
    // pwr gain = pow10(db/10)
    // mag[ampl] gain = pow10(db/20)
    // *** mag_db == pwr_db ***

    // with 'bc -l', l() = log base e
    // log10(n) = l(n)/l(10)
    // 10^x = e^(x*ln(10)) = e(x*l(10))

#ifdef WF_INFO
    float max_dB = wf->maxdb;
    float min_dB = wf->mindb;
    float range_dB = max_dB - min_dB;
    float pix_per_dB = 255.0 / range_dB;
#endif

    int bin = 0, _bin = -1;
    float p, dB;

    float pwr_out[WF_WIDTH];
    memset(pwr_out, 0, sizeof(pwr_out));

    u1_t cma_avgs[WF_WIDTH];
    if (wf->interp == WF_CMA) memset(cma_avgs, 0, sizeof(cma_avgs));

#define LTRIG 0
//#define LTRIG 300
#if LTRIG
    static int dbg_bin;
    dbg_bin++;
    if (dbg_bin == LTRIG) {
        real_printf("bins:\n");
        for (i = 0; i < wf->fft_used_limit; i++)
            real_printf("%d ", bin);
        real_printf("\n");
    }
#endif

    if (wf->fft_used >= wf->plot_width) {
        // FFT >= plot

        if (wf->interp == WF_DROP) {
#ifdef WF_SPEC_INV_DEBUG
            if (wf->trigger) {
                real_printf("$INV DROP_SAMPLE TRIG %s plot_width_clamped=%d\n",
                            kiwi.spectral_inversion ? "REV" : "NORM", wf->plot_width_clamped);
            }
#endif

            for (i = 0; i < wf->plot_width_clamped; i++) {
#ifdef WF_SPEC_INV_DEBUG
                if (wf->trigger) real_printf("%d|%d ", i, wf->drop_sample[i]);
#endif
                pwr_out[i] = pwr[wf->drop_sample[i]];
            }
        }
        else {
#ifdef WF_SPEC_INV_DEBUG
            if (wf->trigger) {
                real_printf("$INV NORMAL_SAMPLE TRIG %s fft_used_limit=%d\n",
                            kiwi.spectral_inversion ? "REV" : "NORM", wf->fft_used_limit);
            }
#endif

            for (i = 0; i < wf->fft_used_limit; i++) {
                p = pwr[i];
                bin = wf->fft2wf_map[i];
                if (bin >= WF_WIDTH || bin < 0) {
                    if (wf->new_map) {

#ifdef WF_INFO
                        if (!bg) printf(">= FFT: Z%d WF_C_NSAMPS %d i %d fft_used %d plot_width %d pix_per_dB %.3f range %.0f:%.0f\n",
                                        wf->zoom, WF_C_NSAMPS, i, wf->fft_used, wf->plot_width, pix_per_dB, max_dB, min_dB);
#endif
                        wf->new_map = FALSE;
                    }
#ifdef WF_SPEC_INV_DEBUG
                    if (wf->trigger) real_printf("###%d### ", i);
#endif

                    wf->fft_used_limit = i; // we now know what the limit is
                    break;
                }
#ifdef WF_SPEC_INV_DEBUG
                if (wf->trigger) real_printf("%d|%d ", i, bin);
#endif

#if LTRIG
                if (dbg_bin == LTRIG)
                    real_printf("%d:%.0f(%.1e) ", bin, 10.0 * log10f(p * wf->fft_scale[0] + 1e-30F) + wf->fft_offset, p);
#endif

                if (bin == _bin) {

                    // Using the max or min value when multiple FFT values per bin gives low-level artifacts!
                    switch (wf->interp) {
                    case WF_CMA:
                        pwr_out[bin] += p;
                        cma_avgs[bin]++;
                        break;
                    case WF_MAX:
                        if (p > pwr_out[bin]) pwr_out[bin] = p;
                        break; // gives dark lines
                    case WF_MIN:
                        if (p < pwr_out[bin]) pwr_out[bin] = p;
                        break; // gives bright lines
                    case WF_LAST:
                        pwr_out[bin] = p;
                        break; // using last value (random min/max) seems okay
                    default:
                        break;
                    }
                }
                else {
                    if (wf->interp == WF_CMA) {
                        pwr_out[bin] = p;
                        cma_avgs[bin] = 1;
                    }
                    else {
                        pwr_out[bin] = p;
                    }
                    _bin = bin;
                }
            }
        }

#ifdef SHOW_MAX_MIN_DB
        float dBs_f[WF_WIDTH];
        int dBs[WF_WIDTH];
#endif

#if LTRIG
        if (dbg_bin == LTRIG) {
            real_printf("\n\navgs:\n");
            for (i = 0; i < WF_WIDTH; i++)
                real_printf("%d ", cma_avgs[i]);
            real_printf("\n\nout:\n");
        }
#endif

        for (i = 0; i < WF_WIDTH; i++) {
#if 0
                if (dbg_bin == LTRIG)
                    real_printf("%.6e ", wf->fft_scale[i]);
#endif

            float scale;
            if (wf->interp == WF_CMA) {
                // A fft2wf_map[] value causing two FFT values to average into one bin is common.
                // So we fold avgs == 2 into wf->fft_scale_div2 computed earlier and save the divide.
                int avgs = cma_avgs[i];
                scale = (avgs == 1) ? wf->fft_scale[i] : ((avgs == 2) ? wf->fft_scale_div2[i] : (wf->fft_scale[i] / avgs));
                p = pwr_out[i];
            }
            else {
                scale = wf->fft_scale[i];
                p = pwr_out[i];
            }

            dB = 10.0f * log10f_fast(p * scale + 1e-30F) + wf->fft_offset;

#if LTRIG
            if (dbg_bin == LTRIG)
                real_printf("%d:%.0f ", i, dB);
#endif

#if 0
                if (i >= 300 && i <= 400 && (i%5) == 0) dB = -110;
#endif
#if 0
                if (i == 508) printf("Z%d ", wf->zoom);
                if (i >= 509 && i <= 513) printf("%d ", (int) dB);
                if (i == 514) printf("\n");
#endif
#if 0
                //jks
                if (i == 506) printf("Z%d ", wf->zoom);
                if (i >= 507 && i <= 515) {
                    float peak_dB = 10.0 * log10f(pwr_out[i] * wf->fft_scale[i] + 1e-30F) + wf->fft_offset;
                    printf("%d:%.1f|%.1f ", i, dB, peak_dB);
                }
                if (i == 516) printf("\n");
#endif

#ifdef SHOW_MAX_MIN_DB
            dBs_f[i] = dB;
#endif
#ifdef SHOW_MAX_MIN_PWR
            print_max_min_stream_f(&dB_state, P_MAX_MIN_DEMAND, "dB", i, 1, (double)dB);
#endif

            // We map 0..-200 dBm to (u1_t) 255..55
            // If we map it the reverse way, (u1_t) 0..255 => 0..-255 dBm (which is more natural), then the
            // noise in the bottom bits due to the ADPCM compression will effect the high-order dBm bits
            // which is bad.
            if (dB > 0) dB = 0;
            if (dB < -200.0) dB = -200.0;
            dB--;
            *bp++ = (u1_t)(int)dB;

#ifdef SHOW_MAX_MIN_DB
            dBs[i] = *(bp - 1);
#endif
#ifdef SHOW_MAX_MIN_PWR
            print_max_min_stream_i(&buf_state, P_MAX_MIN_DEMAND, "buf", i, 1, (int)*(bp - 1));
#endif
        }

#if LTRIG
        if (dbg_bin == LTRIG)
            real_printf("\n\n");
#endif

#ifdef SHOW_MAX_MIN_DB
        // jks
        printf("Z%d dB_f: ", wf->zoom);
        for (i = 505; i < 514; i++) {
            printf("%d:%.3f ", i, dBs_f[i]);
        }
        printf("\n");
        print_max_min_f("dB_f", dBs_f, WF_WIDTH);
        printf("Z%d dB: ", wf->zoom);
        for (i = 505; i < 514; i++) {
            printf("%d:%d ", i, dBs[i]);
        }
        printf("\n");
        print_max_min_i("dB", dBs, WF_WIDTH);
#endif
    }
    else {
        // FFT < plot
        if (wf->new_map) {
            // printf("< FFT: Z%d WF_C_NSAMPS %d fft_used %d plot_width_clamped %d pix_per_dB %.3f range %.0f:%.0f\n",
            //	wf->zoom, WF_C_NSAMPS, wf->fft_used, wf->plot_width_clamped, pix_per_dB, max_dB, min_dB);
            wf->new_map = FALSE;
        }

        for (i = 0; i < wf->plot_width_clamped; i++) {
            p = pwr[wf->wf2fft_map[i]];

            dB = 10.0f * log10f_fast(p * wf->fft_scale[i] + 1e-30F) + wf->fft_offset;
            if (dB > 0) dB = 0;
            if (dB < -200.0) dB = -200.0;
            dB--;
            *bp++ = (u1_t)(int)dB;
        }
        for (; i < WF_WIDTH; i++) {
            *bp++ = (u1_t)(int)(-201);
        }
    }

#ifdef WF_SPEC_INV_DEBUG
    if (wf->trigger) {
        real_printf("\n\n$INV TRIG END\n");
        wf->trigger = false;
    }
#endif

    if (wf->flush_wf_pipe) {
        out->x_bin_server = (wf->prev_start == -1) ? wf->start : wf->prev_start;
        out->flags_x_zoom_server = (wf->prev_zoom == -1) ? wf->zoom : wf->prev_zoom;
        wf->flush_wf_pipe--;
        if (wf->flush_wf_pipe == 0) {
            // jksd
            printf("PIPE start P%d/C%d zoom P%d/C%d\n", wf->prev_start, wf->start, wf->prev_zoom, wf->zoom);
            wf->prev_start = wf->start;
            wf->prev_zoom = wf->zoom;
        }
    }
    else {
        out->x_bin_server = wf->start;
        out->flags_x_zoom_server = wf->zoom;
    }

    evWF(EC_EVENT, EV_WF, -1, "WF", "compute_frame: fill out buf");

    if (wf->aper == AUTO)
        aperture_auto(wf, buf_p);

    ima_adpcm_state_t adpcm_wf;

    if (use_compression) {
        memset(out->un.adpcm_pad, out->un.buf2[0], sizeof(out->un.adpcm_pad));
        memset(&adpcm_wf, 0, sizeof(ima_adpcm_state_t));
        encode_ima_adpcm_u8_e8(out->un.buf, out->un.buf, ADPCM_PAD + WF_WIDTH, &adpcm_wf);
        wf->out_bytes = (ADPCM_PAD + WF_WIDTH) * sizeof(u1_t) / 2;
        out->flags_x_zoom_server |= WF_FLAGS_COMPRESSION;
    }
    else {
        wf->out_bytes = WF_WIDTH * sizeof(u1_t);
    }

    // sync this waterfall line to audio packet currently going out
    out->seq = wf->snd_seq;
    // if (out->seq != wf->snd->seq)
    //{ real_printf("%d ", wf->snd->seq - out->seq); fflush(stdout); }
    //{ real_printf("ws%d,%d ", out->seq, wf->snd->seq); fflush(stdout); }

    // v1.462: don't release this yet
    // if (wf->no_sync) out->flags_x_zoom_server |= WF_FLAGS_NO_SYNC;
}

void c2s_waterfall_shutdown(void* param) {
    conn_t* c = (conn_t*)(param);
    if (c && c->mc)
        rx_server_websocket(WS_MODE_CLOSE, c->mc);
}
