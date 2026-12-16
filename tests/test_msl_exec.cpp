// Runs the decode-layer Metal kernels from kernels.metal on the CPU, with simdgroups and
// threadgroups emulated by real threads (tests/msl_shim, QE_SHIM_THREADS), and compares their
// outputs with plain reference math written here. Original code.
#define QE_SHIM_THREADS 1
#include "qe_msl_shim.cpp"

using qe_shim::dispatch;
static std::mt19937 rng(42);
static float rnd(float s = 1.0f) { return std::uniform_real_distribution<float>(-s, s)(rng); }
static std::vector<float> rvec(size_t n, float s = 1.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = rnd(s);
    return v;
}
static int fails = 0;
static void expect(const char* what, const std::vector<float>& got, const std::vector<float>& want, double tol) {
    double worst = 0, mx = 1e-12;
    for (size_t i = 0; i < want.size(); ++i) mx = std::max(mx, (double)std::fabs(want[i]));
    for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs((double)got[i] - want[i]) / mx);
    bool ok = worst <= tol && got.size() == want.size();
    std::printf("%s %-44s max rel err %.2e\n", ok ? "ok  " : "FAIL", what, worst);
    fails += !ok;
}
// dispatch a kernel indexed by thread_position_in_grid (1-D or 2-D) in threadgroups of 32
static void grid2(uint nx, uint ny, const std::function<void(uint2)>& f) {
    dispatch(uint3{(nx + 31) / 32, ny, 1}, 32, [&](uint3 tg, uint tid, uint, uint) { f(uint2{tg.x * 32 + tid, tg.y}); });
}

static void test_norms() {
    const uint hd = 64, nh = 5;
    std::vector<float> x = rvec(nh * 2 * hd), w = rvec(hd, 0.2f), y = x, want = x;
    NormArgs a{hd, nh, 1e-6f, 1.0f, 1, 2 * hd};
    dispatch(uint3{nh, 1, 1}, 32, [&](uint3 tg, uint, uint lane, uint) { rms_norm_rows(x.data(), w.data(), y.data(), a, tg.x, lane); });
    for (uint h = 0; h < nh; ++h) {
        double s = 0;
        for (uint i = 0; i < hd; ++i) s += (double)x[h * 2 * hd + i] * x[h * 2 * hd + i];
        double sc = 1.0 / std::sqrt(s / hd + 1e-6);
        for (uint i = 0; i < hd; ++i) want[h * 2 * hd + i] = (float)(x[h * 2 * hd + i] * sc * (w[i] + 1.0));
    }
    expect("rms_norm_rows (strided, zero-centered w)", y, want, 1e-5);

    std::vector<float> z = rvec(nh * hd), y2(nh * hd), w2 = rvec(hd), want2(nh * hd);
    std::vector<float> x2 = rvec(nh * hd);
    NormArgs b{hd, nh, 1e-6f, 0.0f, 1, hd};
    dispatch(uint3{nh, 1, 1}, 32, [&](uint3 tg, uint, uint lane, uint) { rms_norm_gate(x2.data(), w2.data(), z.data(), y2.data(), b, tg.x, lane); });
    for (uint h = 0; h < nh; ++h) {
        double s = 0;
        for (uint i = 0; i < hd; ++i) s += (double)x2[h * hd + i] * x2[h * hd + i];
        double sc = 1.0 / std::sqrt(s / hd + 1e-6);
        for (uint i = 0; i < hd; ++i) {
            double zz = z[h * hd + i];
            want2[h * hd + i] = (float)(x2[h * hd + i] * sc * w2[i] * zz / (1 + std::exp(-zz)));
        }
    }
    expect("rms_norm_gate", y2, want2, 1e-5);
}

static void test_rope() {
    for (uint neox = 0; neox < 2; ++neox) {
        const uint nh = 3, hd = 32, rd = 16, pos = 40000;
        std::vector<float> x = rvec(nh * hd), want = x, cs(rd);
        for (uint i = 0; i < rd / 2; ++i) {
            double th = pos * std::pow(1e7, -2.0 * i / rd);
            cs[i] = (float)std::cos(th);
            cs[rd / 2 + i] = (float)std::sin(th);
        }
        for (uint h = 0; h < nh; ++h)
            for (uint i = 0; i < rd / 2; ++i) {
                uint i0 = neox ? i : 2 * i, i1 = neox ? i + rd / 2 : 2 * i + 1;
                double th = pos * std::pow(1e7, -2.0 * i / rd), x0 = x[h * hd + i0], x1 = x[h * hd + i1];
                want[h * hd + i0] = (float)(x0 * std::cos(th) - x1 * std::sin(th));
                want[h * hd + i1] = (float)(x0 * std::sin(th) + x1 * std::cos(th));
            }
        RopeArgs a{nh, hd, rd, neox, hd};
        grid2(rd / 2, nh, [&](uint2 g) { rope(x.data(), cs.data(), a, g); });
        expect(neox ? "rope neox, pos 40000" : "rope adjacent pairs, pos 40000", x, want, 1e-6);
    }
}

// reference int8 quantization of one row
static void q8_row(const float* x, int n, signed char* q, float* s) {
    float m = 0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
    *s = m / 127.0f;
    float inv = *s > 0 ? 1.0f / *s : 0.0f;
    for (int i = 0; i < n; ++i) q[i] = (signed char)std::lrint(x[i] * inv);
}

static void test_attention() {
    const uint nh = 16, nkv = 2, hd = 256, hdv = 256, T = 300, chunk = 64, G = nh / nkv;
    std::vector<char> kc((size_t)T * nkv * hd), vc((size_t)T * nkv * hdv);
    std::vector<float> ks(T * nkv), vs(T * nkv);
    std::vector<signed char> rk(kc.size()), rv(vc.size());
    std::vector<float> rks(ks.size()), rvs(vs.size());
    KvArgs ka{nkv, hd, hdv, 0};
    for (uint t = 0; t < T; ++t) {
        std::vector<float> k = rvec(nkv * hd, 2.0f), v = rvec(nkv * hdv, 2.0f);
        ka.pos = t;
        dispatch(uint3{nkv, 2, 1}, 32, [&](uint3 tg, uint, uint lane, uint) {
            kv_store_q8(k.data(), v.data(), kc.data(), vc.data(), ks.data(), vs.data(), ka, uint2{tg.x, tg.y}, lane);
        });
        for (uint h = 0; h < nkv; ++h) {
            q8_row(&k[h * hd], hd, &rk[(t * nkv + h) * hd], &rks[t * nkv + h]);
            q8_row(&v[h * hdv], hdv, &rv[(t * nkv + h) * hdv], &rvs[t * nkv + h]);
        }
    }
    bool same = std::memcmp(kc.data(), rk.data(), kc.size()) == 0 && std::memcmp(vc.data(), rv.data(), vc.size()) == 0 &&
                ks == rks && vs == rvs;
    std::printf("%s kv_store_q8 (%u tokens) bit-identical to reference\n", same ? "ok  " : "FAIL", T);
    fails += !same;
    // q laid out per head as [q(hd) | gate(hd)], as in the gated attention projection
    std::vector<float> qg = rvec(nh * 2 * hd, 1.0f), out(nh * hdv), want(nh * hdv);
    const float scale = 1.0f / std::sqrt((float)hd);
    const uint nch = (T + chunk - 1) / chunk;
    std::vector<float> po((size_t)nh * nch * hdv), pml((size_t)nh * nch * 2), sm(G * hd + G * chunk);
    AttnArgs aa{nh, nkv, hd, hdv, T, chunk, scale, 2 * hd};
    dispatch(uint3{nkv, nch, 1}, 32, [&](uint3 tg, uint, uint lane, uint) {
        attn_decode_partial(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), po.data(), pml.data(), aa, uint2{tg.x, tg.y},
                            lane, sm.data());
    });
    CombArgs ca{nh, hdv, nch, 1, 2 * hd};
    grid2(hdv, nh, [&](uint2 g) { attn_combine(po.data(), pml.data(), qg.data() + hd, out.data(), ca, g); });
    for (uint h = 0; h < nh; ++h) {
        uint kh = h / G;
        std::vector<double> sc(T);
        double mx = -1e300;
        for (uint t = 0; t < T; ++t) {
            double s = 0;
            for (uint d = 0; d < hd; ++d) s += (double)qg[h * 2 * hd + d] * rk[(t * nkv + kh) * hd + d] * rks[t * nkv + kh];
            sc[t] = s * scale;
            mx = std::max(mx, sc[t]);
        }
        double L = 0;
        for (auto& s : sc) { s = std::exp(s - mx); L += s; }
        for (uint d = 0; d < hdv; ++d) {
            double o = 0;
            for (uint t = 0; t < T; ++t) o += sc[t] * rv[(t * nkv + kh) * hdv + d] * rvs[t * nkv + kh];
            double gv = qg[h * 2 * hd + hd + d];
            want[h * hdv + d] = (float)(o / L / (1 + std::exp(-gv)));
        }
    }
    expect("attention split-K, 300 tokens, GQA 8, gated", out, want, 2e-5);
    // register-resident kernel, decode mode: 4 simdgroups per threadgroup take 4 key chunks
    {
        std::fill(po.begin(), po.end(), 0.0f);
        std::fill(pml.begin(), pml.end(), 0.0f);
        SeqArgs sa{1, 0, nch, 0};
        FlashArgs fa{0, 4};
        dispatch(uint3{nkv, (nch + 3) / 4, 1}, 128, [&](uint3 tg, uint, uint lane, uint sg) {
            attn_flash(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), po.data(), pml.data(), aa, sa, fa, tg, sg, lane);
        });
        std::vector<float> out2(nh * hdv);
        grid2(hdv, nh, [&](uint2 g) { attn_combine(po.data(), pml.data(), qg.data() + hd, out2.data(), ca, g); });
        expect("attention register-resident, decode, 300 keys", out2, want, 2e-5);
    }
    // long-context decode kernel: one key chunk per simdgroup, lane-per-key scoring, several chunk
    // sizes (chunk edges inside a 32-key block, a last chunk shorter than one block)
    for (uint chd : {32u, 64u, 96u, 160u, 320u}) {
        const uint ncd = (T + chd - 1) / chd;
        std::vector<float> pod((size_t)nh * ncd * hdv), pmld((size_t)nh * ncd * 2), outd(nh * hdv), tq(8 * 256);
        AttnArgs ad{nh, nkv, hd, hdv, T, chd, scale, 2 * hd};
        SeqArgs sd{1, 0, ncd, 0};
        for (uint y = 0; y < (ncd + 3) / 4; ++y)
            for (uint h = 0; h < nkv; ++h)
                dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                    attn_dec<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod.data(), pmld.data(), ad, sd,
                                       uint3{h, y, 0}, tid, sg, lane, tq.data());
                });
        CombArgs cd{nh, hdv, ncd, 1, 2 * hd};
        grid2(hdv, nh, [&](uint2 g) { attn_combine(pod.data(), pmld.data(), qg.data() + hd, outd.data(), cd, g); });
        char name[96];
        std::snprintf(name, sizeof name, "attention long-context decode, 300 keys, chunk %u", chd);
        expect(name, outd, want, 2e-5);
    }
    // staged-key variant (round 22): same chunks and partials; the per-chunk partials must equal attn_dec's
    for (uint chd : {32u, 64u, 96u, 160u, 320u}) {
        const uint ncd = (T + chd - 1) / chd;
        std::vector<float> pod((size_t)nh * ncd * hdv), pmld((size_t)nh * ncd * 2), pod1((size_t)nh * ncd * hdv), pmld1((size_t)nh * ncd * 2);
        std::vector<float> outd(nh * hdv), tq(8 * 256 + 4 * 32 * 33), tq1(8 * 256);
        AttnArgs ad{nh, nkv, hd, hdv, T, chd, scale, 2 * hd};
        SeqArgs sd{1, 0, ncd, 0};
        for (uint y = 0; y < (ncd + 3) / 4; ++y)
            for (uint h = 0; h < nkv; ++h) {
                dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                    attn_dec2<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod.data(), pmld.data(), ad, sd,
                                        uint3{h, y, 0}, tid, sg, lane, tq.data());
                });
                dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                    attn_dec<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod1.data(), pmld1.data(), ad, sd,
                                       uint3{h, y, 0}, tid, sg, lane, tq1.data());
                });
            }
        CombArgs cd{nh, hdv, ncd, 1, 2 * hd};
        grid2(hdv, nh, [&](uint2 g) { attn_combine(pod.data(), pmld.data(), qg.data() + hd, outd.data(), cd, g); });
        char name[96];
        std::snprintf(name, sizeof name, "attention staged-key decode, 300 keys, chunk %u", chd);
        expect(name, outd, want, 2e-5);
        std::snprintf(name, sizeof name, "attention staged-key decode partials equal attn_dec, chunk %u", chd);
        expect(name, pod, pod1, 0.0);
    }
    // round 34 kernel 10 (attn_decv): same chunks, partials and (max, sum) must equal attn_dec's exactly
    for (uint chd : {32u, 64u, 96u, 160u, 320u}) {
        const uint ncd = (T + chd - 1) / chd;
        std::vector<float> pod((size_t)nh * ncd * hdv), pmld((size_t)nh * ncd * 2), pod1((size_t)nh * ncd * hdv), pmld1((size_t)nh * ncd * 2);
        std::vector<float> tq(8 * 256), tq1(8 * 256);
        AttnArgs ad{nh, nkv, hd, hdv, T, chd, scale, 2 * hd};
        SeqArgs sd{1, 0, ncd, 0};
        for (uint y = 0; y < (ncd + 3) / 4; ++y)
            for (uint h = 0; h < nkv; ++h) {
                dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                    attn_decv<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod.data(), pmld.data(), ad, sd,
                                        uint3{h, y, 0}, tid, sg, lane, tq.data());
                });
                dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                    attn_dec<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod1.data(), pmld1.data(), ad, sd,
                                       uint3{h, y, 0}, tid, sg, lane, tq1.data());
                });
            }
        char name[96];
        std::snprintf(name, sizeof name, "kernel 10 decode partials equal attn_dec, chunk %u", chd);
        expect(name, pod, pod1, 0.0);
        std::snprintf(name, sizeof name, "kernel 10 decode max and sum equal attn_dec, chunk %u", chd);
        expect(name, pmld, pmld1, 0.0);
    }
    // heads split over simdgroups (round 24, 2 or 4 heads each): partials and (max, sum) equal attn_dec's
    for (uint hps : {2u, 4u})
        for (uint chd : {32u, 96u, 320u}) {
            const uint ncd = (T + chd - 1) / chd, cpt = 4 * hps / 8;
            std::vector<float> pod((size_t)nh * ncd * hdv), pmld((size_t)nh * ncd * 2), pod1((size_t)nh * ncd * hdv), pmld1((size_t)nh * ncd * 2);
            std::vector<float> tq(8 * 256), tq1(8 * 256);
            AttnArgs ad{nh, nkv, hd, hdv, T, chd, scale, 2 * hd};
            SeqArgs sd{1, 0, ncd, 0};
            for (uint h = 0; h < nkv; ++h) {
                for (uint y = 0; y < (ncd + cpt - 1) / cpt; ++y)
                    dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                        if (hps == 2)
                            attn_dech<256, 256, 2>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod.data(), pmld.data(), ad, sd,
                                                   uint3{h, y, 0}, tid, sg, lane, tq.data());
                        else
                            attn_dech<256, 256, 4>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod.data(), pmld.data(), ad, sd,
                                                   uint3{h, y, 0}, tid, sg, lane, tq.data());
                    });
                for (uint y = 0; y < (ncd + 3) / 4; ++y)
                    dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                        attn_dec<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pod1.data(), pmld1.data(), ad, sd,
                                           uint3{h, y, 0}, tid, sg, lane, tq1.data());
                    });
            }
            char name[96];
            std::snprintf(name, sizeof name, "head-split decode (%u heads) partials equal attn_dec, chunk %u", hps, chd);
            expect(name, pod, pod1, 0.0);
            std::snprintf(name, sizeof name, "head-split decode (%u heads) max and sum equal attn_dec, chunk %u", hps, chd);
            expect(name, pmld, pmld1, 0.0);
            // round 35 kernels 11 / 12: same split, wide loads
            std::vector<float> pov(pod.size()), pmlv(pmld.size());
            for (uint h = 0; h < nkv; ++h)
                for (uint y = 0; y < (ncd + cpt - 1) / cpt; ++y)
                    dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                        if (hps == 2)
                            attn_dechv<256, 256, 2>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pov.data(), pmlv.data(), ad, sd,
                                                    uint3{h, y, 0}, tid, sg, lane, tq.data());
                        else
                            attn_dechv<256, 256, 4>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pov.data(), pmlv.data(), ad, sd,
                                                    uint3{h, y, 0}, tid, sg, lane, tq.data());
                    });
            std::snprintf(name, sizeof name, "kernel %u decode partials equal attn_dec, chunk %u", hps == 4 ? 11u : 12u, chd);
            expect(name, pov, pod1, 0.0);
            std::snprintf(name, sizeof name, "kernel %u decode max and sum equal attn_dec, chunk %u", hps == 4 ? 11u : 12u, chd);
            expect(name, pmlv, pmld1, 0.0);
            if (hps == 4) {  // round 50 kernel 13: kernel 11 with the value loads batched, same sums
                std::vector<float> pow_(pod.size()), pmlw(pmld.size());
                for (uint h = 0; h < nkv; ++h)
                    for (uint y = 0; y < (ncd + cpt - 1) / cpt; ++y)
                        dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                            attn_dechw<256, 256, 4>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), pow_.data(), pmlw.data(), ad, sd,
                                                    uint3{h, y, 0}, tid, sg, lane, tq.data());
                        });
                std::snprintf(name, sizeof name, "kernel 13 decode partials equal attn_dec, chunk %u", chd);
                expect(name, pow_, pod1, 0.0);
                std::snprintf(name, sizeof name, "kernel 13 decode max and sum equal attn_dec, chunk %u", chd);
                expect(name, pmlw, pmld1, 0.0);
            }
        }
    // prompt mode: nt query tokens at the end of the cache (token i sees T0 + i keys), chunk 128,
    // then attn_seq_combine; compared with the same reference per token
    {
        const uint nt = 6, T0 = T - nt + 1, ch = 128, nchs = (T + ch - 1) / ch, qrow = nh * 2 * hd;
        std::vector<float> qs = rvec((size_t)nt * qrow, 1.0f), o3((size_t)nt * nh * hdv), w3((size_t)nt * nh * hdv);
        std::vector<float> po3((size_t)nt * nh * nchs * hdv), pml3((size_t)nt * nh * nchs * 2);
        AttnArgs a3{nh, nkv, hd, hdv, T0, ch, scale, 2 * hd};
        SeqArgs sa{nt, qrow, nchs, 0};
        FlashArgs fa{1, 4};
        dispatch(uint3{nkv, nchs, (nt + 3) / 4}, 128, [&](uint3 tg, uint, uint lane, uint sg) {
            attn_flash(qs.data(), kc.data(), ks.data(), vc.data(), vs.data(), po3.data(), pml3.data(), a3, sa, fa, tg, sg, lane);
        });
        CombArgs c3{nh, hdv, 0, 1, 2 * hd};
        CombSeq cs{nt, T0, ch, nchs, qrow, nh * hdv};
        dispatch(uint3{(hdv + 31) / 32, nh, nt}, 32, [&](uint3 tg, uint tid, uint, uint) {
            attn_seq_combine(po3.data(), pml3.data(), qs.data() + hd, o3.data(), c3, cs, uint3{tg.x * 32 + tid, tg.y, tg.z});
        });
        for (uint tok = 0; tok < nt; ++tok) {
            const uint Tt = T0 + tok;
            const float* qt = &qs[(size_t)tok * qrow];
            for (uint h = 0; h < nh; ++h) {
                uint kh = h / G;
                std::vector<double> sc(Tt);
                double mx = -1e300;
                for (uint t = 0; t < Tt; ++t) {
                    double sum = 0;
                    for (uint d = 0; d < hd; ++d) sum += (double)qt[h * 2 * hd + d] * rk[(t * nkv + kh) * hd + d] * rks[t * nkv + kh];
                    sc[t] = sum * scale;
                    mx = std::max(mx, sc[t]);
                }
                double L = 0;
                for (auto& v : sc) { v = std::exp(v - mx); L += v; }
                for (uint d = 0; d < hdv; ++d) {
                    double o = 0;
                    for (uint t = 0; t < Tt; ++t) o += sc[t] * rv[(t * nkv + kh) * hdv + d] * rvs[t * nkv + kh];
                    double gv = qt[h * 2 * hd + hd + d];
                    w3[((size_t)tok * nh + h) * hdv + d] = (float)(o / L / (1 + std::exp(-gv)));
                }
            }
        }
        expect("attention register-resident, prompt, 6 tokens", o3, w3, 2e-5);
        // matrix-unit kernel on the same inputs: 4 tokens per threadgroup (6 = one full group and a
        // partial one), chunk 128 so chunk edges fall inside 16-key tiles and inside the causal window
        std::fill(po3.begin(), po3.end(), 0.0f);
        std::fill(pml3.begin(), pml3.end(), 0.0f);
        std::vector<float> o4((size_t)nt * nh * hdv), tgm(16 * 256 + 8 * 320 + 1);
        for (uint z = 0; z < (nt + 3) / 4; ++z)
            for (uint c = 0; c < nchs; ++c)
                for (uint h = 0; h < nkv; ++h)
                    dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                        attn_mma<256, 256, 4>(qs.data(), kc.data(), ks.data(), vc.data(), vs.data(), po3.data(), pml3.data(), a3, sa,
                                           uint3{h, c, z}, tid, sg, lane, tgm.data());
                    });
        dispatch(uint3{(hdv + 31) / 32, nh, nt}, 32, [&](uint3 tg, uint tid, uint, uint) {
            attn_seq_combine(po3.data(), pml3.data(), qs.data() + hd, o4.data(), c3, cs, uint3{tg.x * 32 + tid, tg.y, tg.z});
        });
        expect("attention matrix units, prompt, 6 tokens", o4, w3, 2e-5);
        // chunk 40 (not a multiple of the 16-key tile) and 11 tokens
        {
            const uint nt5 = 11, T5 = T - nt5 + 1, ch5 = 40, nc5 = (T + ch5 - 1) / ch5;
            std::vector<float> q5 = rvec((size_t)nt5 * qrow, 1.0f), o5((size_t)nt5 * nh * hdv), w5((size_t)nt5 * nh * hdv);
            std::vector<float> po5((size_t)nt5 * nh * nc5 * hdv), pml5((size_t)nt5 * nh * nc5 * 2);
            AttnArgs a5{nh, nkv, hd, hdv, T5, ch5, scale, 2 * hd};
            SeqArgs s5{nt5, qrow, nc5, 0};
            for (uint z = 0; z < (nt5 + 7) / 8; ++z)
                for (uint c = 0; c < nc5; ++c)
                    for (uint h = 0; h < nkv; ++h)
                        dispatch(uint3{1, 1, 1}, 256, [&](uint3, uint tid, uint lane, uint sg) {
                            attn_mma<256, 256, 8>(q5.data(), kc.data(), ks.data(), vc.data(), vs.data(), po5.data(), pml5.data(), a5,
                                               s5, uint3{h, c, z}, tid, sg, lane, tgm.data());
                        });
            CombSeq cs5{nt5, T5, ch5, nc5, qrow, nh * hdv};
            dispatch(uint3{(hdv + 31) / 32, nh, nt5}, 32, [&](uint3 tg, uint tid, uint, uint) {
                attn_seq_combine(po5.data(), pml5.data(), q5.data() + hd, o5.data(), c3, cs5, uint3{tg.x * 32 + tid, tg.y, tg.z});
            });
            for (uint tok = 0; tok < nt5; ++tok) {
                const uint Tt = T5 + tok;
                const float* qt = &q5[(size_t)tok * qrow];
                for (uint h = 0; h < nh; ++h) {
                    uint kh = h / G;
                    std::vector<double> sc(Tt);
                    double mx = -1e300;
                    for (uint t = 0; t < Tt; ++t) {
                        double sum = 0;
                        for (uint d = 0; d < hd; ++d) sum += (double)qt[h * 2 * hd + d] * rk[(t * nkv + kh) * hd + d] * rks[t * nkv + kh];
                        sc[t] = sum * scale;
                        mx = std::max(mx, sc[t]);
                    }
                    double L = 0;
                    for (auto& v : sc) { v = std::exp(v - mx); L += v; }
                    for (uint d = 0; d < hdv; ++d) {
                        double o = 0;
                        for (uint t = 0; t < Tt; ++t) o += sc[t] * rv[(t * nkv + kh) * hdv + d] * rvs[t * nkv + kh];
                        double gv = qt[h * 2 * hd + hd + d];
                        w5[((size_t)tok * nh + h) * hdv + d] = (float)(o / L / (1 + std::exp(-gv)));
                    }
                }
            }
            expect("attention matrix units x8, prompt, 11 tokens, chunk 40", o5, w5, 2e-5);
        }
    }
}

static void test_delta_net(uint layout, uint ba_grouped) {
    const uint nk = 2, dk = 128, nv = 4, dv = 128, K = 4, ratio = nv / nk;
    const uint qk = nk * dk, vd = nv * dv, conv_dim = 2 * qk + vd;
    DnArgs a{nk, dk, nv, dv, K, layout, ba_grouped, 1, 0, 1};
    std::vector<float> cw = rvec(conv_dim * K, 0.5f), cb = rvec(conv_dim, 0.1f), A(nv), dt = rvec(nv, 0.5f), nw = rvec(dv, 0.2f);
    for (auto& x : A) x = -std::exp(rnd(0.5f));
    for (auto& x : nw) x += 1.0f;
    std::vector<float> state((K - 1) * conv_dim, 0.f), S((size_t)nv * dk * dv, 0.f);
    std::vector<float> rstate = state, rS = S;
    double worst = 0;
    for (int step = 0; step < 5; ++step) {
        const uint nin = conv_dim + vd;
        std::vector<float> src = rvec(nin), ba = rvec(2 * nv, 1.0f);
        // GPU path
        std::vector<float> x(conv_dim), z(vd), y(conv_dim), o(vd), out(vd);
        if (layout == 0) {
            std::copy(src.begin(), src.begin() + conv_dim, x.begin());
            std::copy(src.begin() + conv_dim, src.end(), z.begin());
        } else {
            if (layout == 1) std::copy(src.begin() + conv_dim, src.end(), z.begin());
            grid2(nin, 1, [&](uint2 g) { dn_unpack(src.data(), x.data(), z.data(), a, g.x); });
        }
        grid2(conv_dim, 1, [&](uint2 g) { dn_conv(x.data(), state.data(), cw.data(), cb.data(), y.data(), a, g.x); });
        dispatch(uint3{2 * nk, 1, 1}, 32, [&](uint3 tg, uint, uint lane, uint) { dn_qk_norm(y.data(), a, tg.x, lane); });
        grid2(dv, nv, [&](uint2 g) { dn_step(y.data(), ba.data(), A.data(), dt.data(), S.data(), o.data(), a, g); });
        NormArgs na{dv, nv, 1e-6f, 0.0f, 1, dv};
        dispatch(uint3{nv, 1, 1}, 32, [&](uint3 tg, uint, uint lane, uint) { rms_norm_gate(o.data(), nw.data(), z.data(), out.data(), na, tg.x, lane); });
        // reference path (double), same equations as the CPU engine
        std::vector<double> rx(conv_dim), rz(vd);
        if (layout == 0) {
            for (uint i = 0; i < conv_dim; ++i) rx[i] = src[i];
            for (uint i = 0; i < vd; ++i) rz[i] = src[conv_dim + i];
        } else {
            const uint grp = 2 * dk + ratio * dv * (layout == 2 ? 2 : 1);
            for (uint g = 0; g < nk; ++g) {
                for (uint i = 0; i < dk; ++i) { rx[g * dk + i] = src[g * grp + i]; rx[qk + g * dk + i] = src[g * grp + dk + i]; }
                for (uint i = 0; i < ratio * dv; ++i) {
                    rx[2 * qk + g * ratio * dv + i] = src[g * grp + 2 * dk + i];
                    if (layout == 2) rz[g * ratio * dv + i] = src[g * grp + 2 * dk + ratio * dv + i];
                }
            }
            if (layout == 1) for (uint i = 0; i < vd; ++i) rz[i] = src[conv_dim + i];
        }
        std::vector<double> ry(conv_dim);
        for (uint c = 0; c < conv_dim; ++c) {
            double s = cb[c];
            for (uint j = 0; j + 1 < K; ++j) s += (double)cw[c * K + j] * rstate[j * conv_dim + c];
            s += (double)cw[c * K + K - 1] * rx[c];
            ry[c] = s / (1 + std::exp(-s));
            for (uint j = 0; j + 2 < K; ++j) rstate[j * conv_dim + c] = rstate[(j + 1) * conv_dim + c];
            rstate[(K - 2) * conv_dim + c] = (float)rx[c];
        }
        for (uint r = 0; r < 2 * nk; ++r) {
            double s = 0;
            for (uint i = 0; i < dk; ++i) s += ry[r * dk + i] * ry[r * dk + i];
            double sc = 1 / std::sqrt(s + 1e-6) * (r < nk ? 1 / std::sqrt((double)dk) : 1.0);
            for (uint i = 0; i < dk; ++i) ry[r * dk + i] *= sc;
        }
        std::vector<float> want(vd);
        for (uint h = 0; h < nv; ++h) {
            uint kh = h / ratio;
            double braw = ba_grouped ? ba[(h / ratio) * 2 * ratio + h % ratio] : ba[h];
            double araw = ba_grouped ? ba[(h / ratio) * 2 * ratio + ratio + h % ratio] : ba[nv + h];
            double g = A[h] * std::log1p(std::exp(araw + dt[h])), eg = std::exp(g), beta = 1 / (1 + std::exp(-braw));
            std::vector<double> oh(dv);
            for (uint j = 0; j < dv; ++j) {
                double kv = 0;
                for (uint i = 0; i < dk; ++i) kv += rS[(h * dk + i) * dv + j] * eg * ry[qk + kh * dk + i];
                double delta = beta * (ry[2 * qk + h * dv + j] - kv);
                double acc = 0;
                for (uint i = 0; i < dk; ++i) {
                    double s = rS[(h * dk + i) * dv + j] * eg + ry[qk + kh * dk + i] * delta;
                    rS[(h * dk + i) * dv + j] = (float)s;
                    acc += s * ry[kh * dk + i];
                }
                oh[j] = acc;
            }
            double ss = 0;
            for (uint j = 0; j < dv; ++j) ss += oh[j] * oh[j];
            double sc = 1 / std::sqrt(ss / dv + 1e-6);
            for (uint j = 0; j < dv; ++j) {
                double zz = rz[h * dv + j];
                want[h * dv + j] = (float)(oh[j] * sc * nw[j] * zz / (1 + std::exp(-zz)));
            }
        }
        double mx = 1e-12, e = 0;
        for (uint i = 0; i < vd; ++i) mx = std::max(mx, (double)std::fabs(want[i]));
        for (uint i = 0; i < vd; ++i) e = std::max(e, std::fabs((double)out[i] - want[i]) / mx);
        worst = std::max(worst, e);
    }
    bool ok = worst < 5e-5;
    std::printf("%s delta-net layout %u ba_grouped %u, 5 steps       max rel err %.2e\n", ok ? "ok  " : "FAIL", layout, ba_grouped, worst);
    fails += !ok;
}

// dn_conv_seq keeping its state after 4 of 9 tokens matches a 4-token run
static void test_dn_conv_save() {
    const uint nk = 1, dk = 8, nv = 2, dv = 8, K = 4, nt = 9, conv_dim = 2 * nk * dk + nv * dv;
    DnArgs a{nk, dk, nv, dv, K, 0, 0, 1, 0, 1};
    std::vector<float> x = rvec((size_t)nt * conv_dim, 1.0f), cw = rvec((size_t)conv_dim * K, 0.5f), cb = rvec(conv_dim, 0.1f);
    std::vector<float> st0 = rvec((size_t)(K - 1) * conv_dim, 0.5f), st1 = st0, keep(st0.size() * 4), y0((size_t)nt * conv_dim), y1(y0);
    SeqArgs s9{nt, conv_dim, conv_dim, 4}, s4{4, conv_dim, conv_dim, 0};
    for (uint ch = 0; ch < conv_dim; ++ch) {
        dn_conv_seq(x.data(), st0.data(), cw.data(), cb.data(), y0.data(), a, s9, keep.data(), ch);
        dn_conv_seq(x.data(), st1.data(), cw.data(), cb.data(), y1.data(), a, s4, nullptr, ch);
    }
    std::vector<float> k3(keep.begin() + 3 * (long)st1.size(), keep.end());
    expect("dn_conv_seq state kept after 4 of 9 tokens vs a 4-token run", k3, st1, 0);
}

// dn_scan_reg (state in registers) against dn_scan over a 37-token chunk, both final state and outputs;
// dv = 100 leaves a partial block of 8 columns
static void test_dn_scan_reg(uint ba_grouped) {
    const uint nk = 2, dk = 128, nv = 4, dv = 100, nt = 37, conv_dim = 2 * nk * dk + nv * dv, vd = nv * dv;
    DnArgs a{nk, dk, nv, dv, 4, 0, ba_grouped, 1, 0, 1};
    std::vector<float> y = rvec((size_t)nt * conv_dim, 1.0f), ba = rvec((size_t)nt * 2 * nv, 1.0f), dt = rvec(nv, 0.5f), A(nv);
    for (auto& x : A) x = -std::exp(rnd(0.5f));
    for (uint t = 0; t < nt; ++t)  // unit-norm q and k rows, like dn_qk_norm_seq output
        for (uint r = 0; r < 2 * nk; ++r) {
            float* p = &y[(size_t)t * conv_dim + r * dk];
            double ss = 0;
            for (uint i = 0; i < dk; ++i) ss += (double)p[i] * p[i];
            for (uint i = 0; i < dk; ++i) p[i] = (float)(p[i] / std::sqrt(ss));
        }
    std::vector<float> S0 = rvec((size_t)nv * dk * dv, 0.3f), S1 = S0, S2 = S0, o0((size_t)nt * vd), o1((size_t)nt * vd), o2(o0);
    std::vector<float> V0(S0.size() * 11), V1(S0.size() * 11);
    SeqArgs sa{nt, conv_dim, vd, 11};  // also keep the state after 11 tokens
    std::vector<float> tgm((32 + 2) * dk);
    for (uint h = 0; h < nv; ++h)
        for (uint b = 0; b < (dv + 31) / 32; ++b)
            dispatch(uint3{1, 1, 1}, 32, [&](uint3, uint, uint lane, uint) {
                dn_scan(y.data(), ba.data(), A.data(), dt.data(), S0.data(), o0.data(), a, sa, V0.data(), uint2{b, h}, lane, tgm.data());
            });
    dispatch(uint3{(dv + 7) / 8, nv, 1}, 32, [&](uint3 tg, uint, uint lane, uint) {
        dn_scan_reg<128>(y.data(), ba.data(), A.data(), dt.data(), S1.data(), o1.data(), a, sa, V1.data(), uint2{tg.x, tg.y}, lane);
    });
    SeqArgs s11{11, conv_dim, vd, 0};
    dispatch(uint3{(dv + 7) / 8, nv, 1}, 32, [&](uint3 tg, uint, uint lane, uint) {
        dn_scan_reg<128>(y.data(), ba.data(), A.data(), dt.data(), S2.data(), o2.data(), a, s11, nullptr, uint2{tg.x, tg.y}, lane);
    });
    expect(ba_grouped ? "dn_scan_reg vs dn_scan outputs, 37 tokens, grouped ba" : "dn_scan_reg vs dn_scan outputs, 37 tokens", o1, o0, 2e-5);
    expect("dn_scan_reg vs dn_scan final state", S1, S0, 2e-5);
    std::vector<float> K0(V0.end() - (long)S0.size(), V0.end()), K1(V1.end() - (long)S0.size(), V1.end());
    expect("dn_scan_reg state kept after 11 tokens vs an 11-token scan", K1, S2, 1e-6);
    expect("dn_scan state kept after 11 tokens vs an 11-token scan", K0, S2, 2e-5);
}

// tiled GEMM shapes against a double reference: 100 rows, 75 tokens (partial tiles in both directions),
// tokens gathered through xi / scattered through yi in reverse order
template <uint TR, uint TC>
static void test_gemm_tile_shape(const char* what) {
    const uint nrows = 100, ncols = 96, nt = 75, xs = 100, ys = 130;
    std::vector<float> W = rvec((size_t)nrows * ncols), X = rvec((size_t)nt * xs), Y((size_t)nt * ys, 0.0f), want((size_t)nt * ys, 0.0f);
    std::vector<ulong> offs{0};
    std::vector<uint2> grp{uint2{0, nt}};
    std::vector<uint> xi(nt), yi(nt);
    for (uint t = 0; t < nt; ++t) { xi[t] = t; yi[t] = nt - 1 - t; }
    GemvArgs ga{nrows, ncols, (ulong)ncols * 4, 0, xs, ys};
    std::vector<float> tgm(std::max(32 * (TR + TC), TR * TC) + 1);
    for (uint ty = 0; ty < (nt + TC - 1) / TC; ++ty)
        for (uint tx = 0; tx < (nrows + TR - 1) / TR; ++tx)
            dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint, uint sg) {
                gemm_tile<DQ_F32, TR, TC>((const uchar*)W.data(), X.data(), Y.data(), ga, offs.data(), grp.data(), xi.data(), yi.data(),
                                          uint3{tx, ty, 0}, tid, sg, tgm.data());
            });
    for (uint t = 0; t < nt; ++t)
        for (uint r = 0; r < nrows; ++r) {
            double acc = 0;
            for (uint k = 0; k < ncols; ++k) acc += (double)W[(size_t)r * ncols + k] * X[(size_t)t * xs + k];
            want[(size_t)yi[t] * ys + r] = (float)acc;
        }
    expect(what, Y, want, 2e-5);
}

// few-token GEMM (verify passes): groups of 1, 3, 8 and 11 tokens in 3 matrices, gathered and scattered
static void test_gemm_few() {
    const uint nrows = 37, ncols = 96, xs = 100, ys = 50, nmat = 4, SG = 2;
    const uint cnt[nmat] = {1, 3, 8, 11};
    uint nt = 0;
    for (uint c : cnt) nt += c;
    std::vector<float> W = rvec((size_t)nmat * nrows * ncols), X = rvec((size_t)nt * xs), Y((size_t)nt * ys, 0.0f), want(Y.size(), 0.0f);
    std::vector<ulong> offs(nmat);
    std::vector<uint2> grp(nmat);
    std::vector<uint> xi(nt), yi(nt);
    for (uint z = 0, at = 0; z < nmat; ++z) { offs[z] = (ulong)z * nrows * ncols * 4; grp[z] = uint2{at, cnt[z]}; at += cnt[z]; }
    for (uint t = 0; t < nt; ++t) { xi[t] = (t * 7) % nt; yi[t] = nt - 1 - t; }
    GemvArgs ga{nrows, ncols, (ulong)ncols * 4, 0, xs, ys};
    for (uint z = 0; z < nmat; ++z)
        for (uint tx = 0; tx < (nrows + 4 * SG - 1) / (4 * SG); ++tx)
            dispatch(uint3{1, 1, 1}, 32 * SG, [&](uint3, uint, uint lane, uint sg) {
                gemm_few<DQ_F32, 4, 8>((const uchar*)W.data(), X.data(), Y.data(), ga, offs.data(), grp.data(), xi.data(), yi.data(),
                                       uint3{tx, 0, z}, sg, lane, SG);
            });
    for (uint z = 0; z < nmat; ++z)
        for (uint t = grp[z].x; t < grp[z].x + grp[z].y; ++t)
            for (uint r = 0; r < nrows; ++r) {
                double acc = 0;
                for (uint k = 0; k < ncols; ++k) acc += (double)W[((size_t)z * nrows + r) * ncols + k] * X[(size_t)xi[t] * xs + k];
                want[(size_t)yi[t] * ys + r] = (float)acc;
            }
    expect("gemm_few f32, groups of 1/3/8/11 tokens", Y, want, 2e-5);
}

// Q8_0 fast GEMV against a double reference, with the host's split-K choice (sgs from the block count)
template <int NR>
static void test_q8_0_fast(uint nrows, uint ncols, uint nmat) {
    const uint nblk = ncols / 32, rb = nblk * 34;
    const uint sgs = std::max(1u, std::min(8u, nblk / 16));
    std::vector<uchar> W((size_t)nmat * nrows * rb);
    std::vector<float> X = rvec((size_t)nmat * ncols), Y((size_t)nmat * nrows, 0.0f), want(Y.size());
    std::vector<ulong> offs(nmat);
    for (uint z = 0; z < nmat; ++z) offs[z] = (ulong)z * nrows * rb;
    for (size_t b = 0; b < W.size() / 34; ++b) {
        const half d = (half)(0.01f + 0.02f * std::fabs(rnd()));
        std::memcpy(&W[b * 34], &d, 2);
        for (int j = 0; j < 32; ++j) W[b * 34 + 2 + j] = (uchar)(signed char)(int)std::lround(rnd(127.0f));
    }
    GemvArgs ga{nrows, ncols, (ulong)rb, 0, ncols, nrows};
    std::vector<float> tgm(sgs * NR + 1);
    for (uint z = 0; z < nmat; ++z)
        for (uint tx = 0; tx < (nrows + NR - 1) / NR; ++tx)
            dispatch(uint3{1, 1, 1}, 32 * sgs, [&](uint3, uint, uint lane, uint sg) {
                gemv_q8_0_fast<NR>(W.data(), X.data(), Y.data(), ga, offs.data(), uint3{tx, 0, z}, sg, lane, sgs, tgm.data());
            });
    for (uint z = 0; z < nmat; ++z)
        for (uint r = 0; r < nrows; ++r) {
            double acc = 0;
            for (uint b = 0; b < nblk; ++b) {
                const uchar* p = &W[offs[z] + (size_t)r * rb + b * 34];
                half d; std::memcpy(&d, p, 2);
                for (int j = 0; j < 32; ++j) acc += (double)(float)d * (signed char)p[2 + j] * X[(size_t)z * ncols + b * 32 + j];
            }
            want[(size_t)z * nrows + r] = (float)acc;
        }
    char what[96];
    std::snprintf(what, sizeof what, "q8_0 fast gemv r%d, %u x %u x %u (split %u)", NR, nmat, nrows, ncols, sgs);
    expect(what, Y, want, 2e-5);
}

static void test_router() {
    for (uint mode = 0; mode < 3; ++mode)
        for (uint n : {256u, 128u, 60u}) {
            const uint k = 8;
            std::vector<float> lg = rvec(n, 3.0f);
            lg[5] = lg[9] = lg[17] = 5.0f;  // exact ties: lower index first
            std::vector<int> ids(k);
            std::vector<float> w(k);
            TopkArgs a{n, k, mode};
            dispatch(uint3{1, 1, 1}, 32, [&](uint3, uint, uint lane, uint) { router_topk(lg.data(), ids.data(), w.data(), a, lane); });
            std::vector<double> p(n);
            double m = *std::max_element(lg.begin(), lg.end()), s = 0;
            for (uint e = 0; e < n; ++e) { p[e] = mode == 2 ? 1 / (1 + std::exp(-(double)lg[e])) : std::exp(lg[e] - m); s += p[e]; }
            if (mode != 2) for (auto& x : p) x /= s;
            std::vector<int> idx(n);
            for (uint e = 0; e < n; ++e) idx[e] = (int)e;
            std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return p[x] > p[y]; });
            double tot = 0;
            for (uint r = 0; r < k; ++r) tot += p[idx[r]];
            bool ok = true;
            double err = 0;
            for (uint r = 0; r < k; ++r) {
                ok = ok && ids[r] == idx[r];
                double want = mode == 1 ? p[idx[r]] : p[idx[r]] / tot;
                err = std::max(err, std::fabs(w[r] - want));
            }
            ok = ok && err < 1e-6;
            std::printf("%s router_topk mode %u, %u experts, ties          ids %s, weight err %.1e\n", ok ? "ok  " : "FAIL", mode, n,
                        ok ? "match" : "DIFFER", err);
            fails += !ok;
        }
}

// round 40 sparse attention picker: pooled keys, block scores, top-k selection, and attention over the
// chosen key list (attn_decs and attn_decode_partial_sp) against plain reference math
static void test_qsa() {
    const uint dim = 128, bs = 4, nhi = 4, rd = 64, T = 1203, nb = T / bs;
    // pooled keys: blocks 0..nb-1 from raw rows in two calls (the second starts inside a block: ring)
    std::vector<float> raw = rvec((size_t)T * dim, 1.5f), w = rvec(dim, 0.3f), bcs((size_t)nb * rd);
    for (uint b = 0; b < nb; ++b)
        for (uint i = 0; i < rd / 2; ++i) {
            const double th = (double)(b * bs) * std::pow(1e7, -2.0 * i / rd);
            bcs[b * rd + i] = (float)std::cos(th);
            bcs[b * rd + rd / 2 + i] = (float)std::sin(th);
        }
    for (uint ln = 0; ln < 2; ++ln)
        for (uint neox = 0; neox < 2; ++neox) {
            std::vector<float> pool((size_t)nb * dim, 0.0f), ring(bs * dim, 0.0f), tgm(dim + 4);
            const uint split = 601;  // first call: tokens 0..600, second: 601..T-1
            for (uint part = 0; part < 2; ++part) {
                const uint pos0 = part ? split : 0, nt = part ? T - split : split;
                QsaArgs qa{dim, bs, pos0 / bs, pos0, nt, rd, 0, neox, ln, 1e-6f, 1.0f, 0, 0, nhi};
                const uint nbk = (pos0 + nt) / bs - pos0 / bs;
                for (uint g = 0; g < nbk; ++g)
                    dispatch(uint3{1, 1, 1}, 32, [&](uint3, uint, uint lane, uint) {
                        qsa_pool(raw.data() + (size_t)pos0 * dim, ring.data(), pool.data(), w.data(), bcs.data(), qa, g, lane, tgm.data());
                    });
                for (uint j = 0; j < std::min(nt, bs); ++j)
                    for (uint d = 0; d < dim; ++d) qsa_ring(raw.data() + (size_t)pos0 * dim, ring.data(), qa, uint2{d, j});
            }
            std::vector<float> want((size_t)nb * dim);
            for (uint b = 0; b < nb; ++b) {
                double x[128], mu = 0, ss = 0;
                for (uint d = 0; d < dim; ++d) {
                    double s = 0;
                    for (uint j = 0; j < bs; ++j) s += raw[(size_t)(b * bs + j) * dim + d];
                    x[d] = s / bs;
                    mu += x[d];
                }
                mu = ln ? mu / dim : 0.0;
                for (uint d = 0; d < dim; ++d) ss += (x[d] - mu) * (x[d] - mu);
                const double sc = 1.0 / std::sqrt(ss / dim + 1e-6);
                for (uint d = 0; d < dim; ++d) x[d] = (x[d] - mu) * sc * (w[d] + 1.0);
                for (uint i = 0; i < rd / 2; ++i) {
                    const uint i0 = neox ? i : 2 * i, i1 = neox ? i + rd / 2 : 2 * i + 1;
                    const double c = bcs[b * rd + i], sn = bcs[b * rd + rd / 2 + i], x0 = x[i0], x1 = x[i1];
                    x[i0] = x0 * c - x1 * sn;
                    x[i1] = x0 * sn + x1 * c;
                }
                for (uint d = 0; d < dim; ++d) want[(size_t)b * dim + d] = (float)x[d];
            }
            char name[96];
            std::snprintf(name, sizeof name, "qsa pooled keys (%s, %s pairs)", ln ? "layer norm" : "rms norm", neox ? "split" : "adjacent");
            expect(name, pool, want, 2e-5);
        }
    // scores and the top-k: the reference sorts (score desc, block asc); a few exact ties and zeros
    std::vector<float> pool = rvec((size_t)nb * dim, 1.0f), q = rvec(nhi * dim, 1.0f), sc(nb), tq(nhi * dim);
    QsaArgs qa{dim, bs, 0, 0, 0, rd, 0, 1, 0, 1e-6f, 0.0f, nb, 0, nhi};
    dispatch(uint3{(nb + 255) / 256, 1, 1}, 256, [&](uint3 tg, uint tid, uint, uint) {
        qsa_score(q.data(), pool.data(), sc.data(), qa, tg.x, tid, tq.data());
    });
    std::vector<float> wsc(nb);
    for (uint b = 0; b < nb; ++b) {
        double tot = 0;
        for (uint h = 0; h < nhi; ++h) {
            double s = 0;
            for (uint d = 0; d < dim; ++d) s += (double)q[h * dim + d] * pool[(size_t)b * dim + d];
            tot += std::max(s, 0.0);
        }
        wsc[b] = (float)tot;
    }
    expect("qsa block scores (4 heads, relu sum)", sc, wsc, 2e-6);
    for (uint b = 0; b < nb; b += 37) sc[b] = sc[(b * 7 + 3) % nb];  // ties
    for (uint b = 5; b < nb; b += 41) sc[b] = 0.0f;
    for (uint K : {1u, 17u, 100u, 255u, nb - 1}) {
        std::vector<uint> sel(K, ~0u);
        std::vector<float> tm(1124);
        QsaArgs ka{dim, bs, 0, 0, 0, rd, 0, 1, 0, 1e-6f, 0.0f, nb, K, nhi};
        dispatch(uint3{1, 1, 1}, 1024, [&](uint3, uint tid, uint lane, uint sg) { qsa_topk(sc.data(), sel.data(), ka, tid, sg, lane, tm.data()); });
        std::vector<uint> idx(nb);
        for (uint b = 0; b < nb; ++b) idx[b] = b;
        std::stable_sort(idx.begin(), idx.end(), [&](uint x, uint y) { return sc[x] > sc[y]; });
        std::vector<uint> ref(idx.begin(), idx.begin() + K);
        std::sort(ref.begin(), ref.end());
        const bool ok = sel == ref;
        std::printf("%s qsa top %u of %u blocks (ties to the lower block, block order)\n", ok ? "ok  " : "FAIL", K, nb);
        fails += !ok;
    }
    {  // a 64k context: 16383 blocks, the model's 512
        const uint nbb = 16383, K = 512;
        std::vector<float> big(nbb);
        for (auto& x : big) x = std::max(0.0f, rnd(3.0f));
        for (uint b = 0; b < nbb; b += 101) big[b] = big[(b * 13 + 7) % nbb];
        std::vector<uint> sel(K, ~0u);
        std::vector<float> tm(1124);
        QsaArgs ka{dim, bs, 0, 0, 0, rd, 0, 1, 0, 1e-6f, 0.0f, nbb, K, nhi};
        dispatch(uint3{1, 1, 1}, 1024, [&](uint3, uint tid, uint lane, uint sg) { qsa_topk(big.data(), sel.data(), ka, tid, sg, lane, tm.data()); });
        std::vector<uint> idx(nbb);
        for (uint b = 0; b < nbb; ++b) idx[b] = b;
        std::stable_sort(idx.begin(), idx.end(), [&](uint x, uint y) { return big[x] > big[y]; });
        std::vector<uint> ref(idx.begin(), idx.begin() + K);
        std::sort(ref.begin(), ref.end());
        const bool ok = sel == ref;
        std::printf("%s qsa top %u of %u blocks (64k context)\n", ok ? "ok  " : "FAIL", K, nbb);
        fails += !ok;
    }
    // attention over a key list: 9 chosen blocks of 4 plus a tail of 3 (T = 4 * 300 + 3)
    for (uint hd : {256u, 16u}) {
        const uint nh = hd == 256 ? 16 : 4, nkv = 2, G = nh / nkv, hdv = hd;
        std::vector<char> kc((size_t)T * nkv * hd), vc((size_t)T * nkv * hdv);
        std::vector<float> ks(T * nkv), vs(T * nkv);
        for (auto& x : kc) x = (char)(int)rnd(120.0f);
        for (auto& x : vc) x = (char)(int)rnd(120.0f);
        for (auto& x : ks) x = 0.02f + 0.01f * rnd(1.0f);
        for (auto& x : vs) x = 0.02f + 0.01f * rnd(1.0f);
        const uint nsel = 9, npool = T / bs;
        std::vector<uint> sel = {3, 40, 41, 77, 150, 151, 200, 260, 299};
        std::vector<uint> keys;
        for (uint b : sel) for (uint j = 0; j < bs; ++j) keys.push_back(b * bs + j);
        for (uint t = npool * bs; t < T; ++t) keys.push_back(t);
        const uint TL = (uint)keys.size();
        QsaMap mp{nsel * bs, npool * bs, bs};
        std::vector<float> qg = rvec(nh * 2 * hd, 1.0f), want(nh * hdv);
        const float scale = 1.0f / std::sqrt((float)hd);
        for (uint h = 0; h < nh; ++h) {
            const uint kh = h / G;
            std::vector<double> sco(TL);
            double mx = -1e300, L = 0;
            for (uint i = 0; i < TL; ++i) {
                double s = 0;
                const uint t = keys[i];
                for (uint d = 0; d < hd; ++d) s += (double)qg[h * 2 * hd + d] * kc[(t * nkv + kh) * hd + d] * ks[t * nkv + kh];
                sco[i] = s * scale;
                mx = std::max(mx, sco[i]);
            }
            for (auto& s : sco) { s = std::exp(s - mx); L += s; }
            for (uint d = 0; d < hdv; ++d) {
                double o = 0;
                for (uint i = 0; i < TL; ++i) o += sco[i] * vc[(keys[i] * nkv + kh) * hdv + d] * vs[keys[i] * nkv + kh];
                want[h * hdv + d] = (float)(o / L / (1 + std::exp(-(double)qg[h * 2 * hd + hd + d])));
            }
        }
        const uint chunk = 32, nch = (TL + chunk - 1) / chunk;
        std::vector<float> po((size_t)nh * nch * hdv), pml((size_t)nh * nch * 2), out(nh * hdv);
        AttnArgs aa{nh, nkv, hd, hdv, TL, chunk, scale, 2 * hd};
        if (hd == 256) {
            SeqArgs sd{1, 0, nch, 0};
            std::vector<float> tq(8 * 256);
            for (uint y = 0; y < (nch + 3) / 4; ++y)
                for (uint h = 0; h < nkv; ++h)
                    dispatch(uint3{1, 1, 1}, 128, [&](uint3, uint tid, uint lane, uint sg) {
                        attn_decs<256, 256>(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), po.data(), pml.data(), aa, sd,
                                            sel.data(), mp, uint3{h, y, 0}, tid, sg, lane, tq.data());
                    });
        } else {
            std::vector<float> sm(G * hd + G * chunk);
            dispatch(uint3{nkv, nch, 1}, 32, [&](uint3 tg, uint, uint lane, uint) {
                attn_decode_partial_sp(qg.data(), kc.data(), ks.data(), vc.data(), vs.data(), po.data(), pml.data(), aa, sel.data(), mp,
                                       uint2{tg.x, tg.y}, lane, sm.data());
            });
        }
        CombArgs ca{nh, hdv, nch, 1, 2 * hd};
        grid2(hdv, nh, [&](uint2 g) { attn_combine(po.data(), pml.data(), qg.data() + hd, out.data(), ca, g); });
        expect(hd == 256 ? "qsa attention over the key list (attn_decs, hd 256)" : "qsa attention over the key list (generic, hd 16)", out, want, 2e-5);
    }
}

int main() {
    test_q8_0_fast<1>(21, 4096, 1);
    test_q8_0_fast<1>(30, 1024, 2);
    test_q8_0_fast<4>(103, 256, 1);
    test_q8_0_fast<4>(64, 96, 3);
    test_gemm_tile_shape<32, 32>("gemm tile 32x32, 100 rows x 75 tokens");
    test_gemm_tile_shape<64, 32>("gemm tile 64x32, 100 rows x 75 tokens");
    test_gemm_tile_shape<64, 64>("gemm tile 64x64, 100 rows x 75 tokens");
    test_gemm_few();
    test_dn_conv_save();
    test_dn_scan_reg(0);
    test_dn_scan_reg(1);
    test_norms();
    test_rope();
    test_attention();
    test_qsa();
    for (uint layout = 0; layout < 3; ++layout) test_delta_net(layout, layout == 1);
    test_router();
    std::printf("test_msl_exec: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
