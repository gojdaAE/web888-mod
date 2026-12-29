#pragma once

#include <stddef.h>

void snr_logger_init();
void snr_logger_get_cfg_json(char* out, size_t out_sz);
bool snr_logger_save_kv(const char* kv_text, char* errbuf, size_t errbuf_sz);
void snr_logger_clear();
void snr_logger_sample_now();
char* snr_logger_alloc_json();
char* snr_logger_alloc_csv();
