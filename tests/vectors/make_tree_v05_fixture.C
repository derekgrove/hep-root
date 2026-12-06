// Generate compact synthetic TTree fixture for hep-root v0.5.0 Workstream 1 tests:
//   - nested numeric vectors: vector<vector<float>>, vector<vector<int>>, vector<vector<bool>>,
//     vector<vector<vector<int>>> (multi-basket)
//   - strings: scalar std::string, TString, TLeafC (empty, ASCII, Unicode, >255 bytes),
//     std::vector<std::string>, std::vector<TString> (multi-basket, embedded NULs on TString)
//   - compressed floats: split struct with Float16_t & Double32_t (plain, range-quantized,
//     pi/twopi bounds, bit-truncated, fixed array Double32_t[2]), split collection with
//     Float16_t/Double32_t members, and flat TLeafF16/TLeafD32 branches.
//
// Rebuild with ROOT 6.38:
//   root -l -b -q -e 'gSystem->SetBuildDir("/tmp/aclic_ws1", true)' \
//     'tests/vectors/make_tree_v05_fixture.C+("tests/vectors/tree_v05.root")'

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "TBranch.h"
#include "TFile.h"
#include "TString.h"
#include "TTree.h"

struct PackedStruct {
  Float16_t f16_plain;    //
  Float16_t f16_range12;  //[-10, 10, 12]
  Float16_t f16_pi;       //[-pi, pi]
  Float16_t f16_trunc10;  //[0, 0, 10]
  Float16_t f16_trunc15;  //[0, 0, 15]
  Double32_t d32_plain;   //
  Double32_t d32_range16; //[-5, 5, 16]
  Double32_t d32_range32; //[-100, 100]
  Double32_t d32_twopi;   //[-twopi, twopi, 20]
  Double32_t d32_trunc14; //[0, 0, 14]
  Double32_t d32_trunc15; //[0, 0, 15]
  Double32_t d32_arr[2];  //[-20, 20, 16]
  ClassDefNV(PackedStruct, 1);
};

struct PackedItem {
  Float16_t pt;          //[0, 100, 12]
  Float16_t plain_f16;   //
  Double32_t eta;        //[-5, 5, 16]
  Double32_t phi;        //[-pi, pi]
  Double32_t pair_d32[2];//[-10, 10, 16]
  ClassDefNV(PackedItem, 1);
};

#ifdef __ROOTCLING__
#pragma link C++ class PackedStruct+;
#pragma link C++ class PackedItem+;
#pragma link C++ class std::vector<PackedItem>+;
#pragma link C++ class std::vector<std::vector<float>>+;
#pragma link C++ class std::vector<std::vector<int>>+;
#pragma link C++ class std::vector<std::vector<bool>>+;
#pragma link C++ class std::vector<std::vector<std::vector<int>>>+;
#pragma link C++ class std::vector<TString>+;
#endif

static TString make_tstring(const std::string& s) {
  return TString(s.data(), s.size());
}

void make_tree_v05_fixture(const char* out_path = "tree_v05.root") {
  constexpr int kEntries = 10;

  {
    TFile f(out_path, "RECREATE");
    f.SetCompressionSettings(101); // zlib level 1 (compact & fast)
    TTree t("Events", "hep-root v0.5.0 TTree reading completeness fixture");

    // Nested numeric vectors (depth 2 and depth 3)
    std::vector<std::vector<float>> vvf;
    std::vector<std::vector<int>> vvi;
    std::vector<std::vector<bool>> vvb;
    std::vector<std::vector<std::vector<int>>> vvvi;
    t.Branch("vvf", &vvf, 64);
    t.Branch("vvi", &vvi, 64);
    t.Branch("vvb", &vvb, 64);
    t.Branch("vvvi", &vvvi, 64);

    // Strings: scalar std::string, TString, TLeafC, vector<string>, vector<TString>
    std::string s_std;
    TString s_tstr;
    char s_cstr[512];
    std::vector<std::string> vs_std;
    std::vector<TString> vs_tstr;
    t.Branch("s_std", &s_std, 64);
    t.Branch("s_tstr", &s_tstr, 64);
    t.Branch("s_cstr", s_cstr, "s_cstr/C", 64);
    t.Branch("vs_std", &vs_std, 64);
    t.Branch("vs_tstr", &vs_tstr, 64);

    // Split struct with Float16_t & Double32_t variants
    PackedStruct ps{};
    t.Branch("ps", &ps, 64, 99);

    // Split collection with Float16_t & Double32_t members
    std::vector<PackedItem> items;
    t.Branch("items", &items, 64, 99);

    // Flat TLeafF16 & TLeafD32 branches
    Float_t leaf_f16_plain = 0.0f;
    Float_t leaf_f16_range = 0.0f;
    Double_t leaf_d32_plain = 0.0;
    Double_t leaf_d32_range = 0.0;
    t.Branch("leaf_f16_plain", &leaf_f16_plain, "leaf_f16_plain/f", 64);
    t.Branch("leaf_f16_range", &leaf_f16_range, "leaf_f16_range/f[-10,10,12]", 64);
    t.Branch("leaf_d32_plain", &leaf_d32_plain, "leaf_d32_plain/d", 64);
    t.Branch("leaf_d32_range", &leaf_d32_range, "leaf_d32_range/d[-5,5,16]", 64);

    // Simple integer index for sanity cross-check
    Int_t idx = 0;
    t.Branch("idx", &idx, "idx/I", 64);

    // Force multi-basket flushing at entry 4 and 7 so every branch spans multiple baskets
    t.SetAutoFlush(0);

    const std::string nul_str("a\0b", 3);
    const std::string long_str(300, 'x');

    for (int e = 0; e < kEntries; ++e) {
      idx = e;

      // Nested numeric vectors
      if (e == 0) {
        vvf = {};
        vvi = {{}};
        vvb = {{true, false}, {}};
        vvvi = {{{1, 2}, {}}, {}};
      } else if (e == 1) {
        vvf = {{1.5f, -2.25f}, {}, {3.0f}};
        vvi = {{10, 20}, {-5}};
        vvb = {{}, {false, true, true}};
        vvvi = {{}, {{42}}};
      } else if (e == 2) {
        vvf = {{0.0f}};
        vvi = {};
        vvb = {};
        vvvi = {};
      } else {
        int outer = e % 3;
        vvf.clear();
        vvi.clear();
        vvb.clear();
        vvvi.clear();
        for (int i = 0; i < outer; ++i) {
          std::vector<float> rf;
          std::vector<int> ri;
          std::vector<bool> rb;
          std::vector<std::vector<int>> r2;
          for (int j = 0; j < (e + i) % 4; ++j) {
            rf.push_back(static_cast<float>(e) + 0.25f * static_cast<float>(i) - 0.5f * static_cast<float>(j));
            ri.push_back(e * 100 + i * 10 + j - 50);
            rb.push_back(((e + i + j) % 2) == 0);
            std::vector<int> leaf;
            for (int k = 0; k < (j % 3); ++k) {
              leaf.push_back(e * 10 + i * 3 + j + k);
            }
            r2.push_back(leaf);
          }
          vvf.push_back(rf);
          vvi.push_back(ri);
          vvb.push_back(rb);
          vvvi.push_back(r2);
        }
      }

      // Strings
      if (e == 0) {
        s_std = "";
        s_tstr = "";
        s_cstr[0] = '\0';
        vs_std = {};
        vs_tstr = {};
      } else if (e == 1) {
        s_std = "ascii";
        s_tstr = "ascii";
        std::strcpy(s_cstr, "ascii");
        vs_std = {"", "alpha", "μ-beta", long_str};
        vs_tstr = {make_tstring(""), make_tstring("alpha"), make_tstring("μ-beta"), make_tstring(long_str), make_tstring(nul_str)};
      } else if (e == 2) {
        s_std = "μ-unicode-π";
        s_tstr = make_tstring(nul_str);
        std::strcpy(s_cstr, "μ-unicode-π");
        vs_std = {"solo"};
        vs_tstr = {make_tstring("solo")};
      } else if (e == 3) {
        s_std = long_str;
        s_tstr = make_tstring(long_str);
        std::memcpy(s_cstr, long_str.c_str(), long_str.size() + 1);
        vs_std = {"", ""};
        vs_tstr = {make_tstring(""), make_tstring("")};
      } else if (e == 4) {
        s_std = nul_str;
        s_tstr = make_tstring("μ-unicode-π");
        s_cstr[0] = '\0';
        vs_std = {"b1", "b2", "b3"};
        vs_tstr = {make_tstring("b1"), make_tstring(nul_str), make_tstring("b3")};
      } else {
        std::string tag = "entry-" + std::to_string(e);
        s_std = tag;
        s_tstr = make_tstring(tag);
        std::strcpy(s_cstr, tag.c_str());
        if (e % 2 == 0) {
          vs_std = {tag, "μ-" + tag};
          vs_tstr = {make_tstring(tag), make_tstring("μ-" + tag)};
        } else {
          vs_std = {};
          vs_tstr = {};
        }
      }

      // Packed floats (non-dyadic values so 10/12/14/15-bit truncation modes all differ observably)
      double x = (e == 4) ? 0.0 : (-3.13 + 0.73 * e); // [-3.13 .. +3.44], exact 0 at e=4
      double y = (e == 4) ? 0.0 : (-31.3 + 7.3 * e);  // [-31.3 .. +34.4], exact 0 at e=4
      double angle = -2.5 + 0.55 * e;                 // within [-pi, pi]
      ps.f16_plain = static_cast<Float16_t>(x);
      ps.f16_range12 = static_cast<Float16_t>(x);
      ps.f16_pi = static_cast<Float16_t>(angle);
      ps.f16_trunc10 = static_cast<Float16_t>(x * 1.17);
      ps.f16_trunc15 = static_cast<Float16_t>(x * 1.17);
      ps.d32_plain = y;
      ps.d32_range16 = x;
      ps.d32_range32 = y;
      ps.d32_twopi = angle * 1.5;
      ps.d32_trunc14 = x * 1.17;
      ps.d32_trunc15 = x * 1.17;
      ps.d32_arr[0] = -10.3 + 2.1 * e;
      ps.d32_arr[1] = 15.7 - 3.1 * e;

      leaf_f16_plain = static_cast<Float_t>(x);
      leaf_f16_range = static_cast<Float_t>(x);
      leaf_d32_plain = y;
      leaf_d32_range = x;

      items.clear();
      int nitems = e % 3;
      for (int i = 0; i < nitems; ++i) {
        PackedItem it{};
        it.pt = static_cast<Float16_t>(12.5 + 15.0 * i + 2.5 * e);
        it.plain_f16 = static_cast<Float16_t>(-1.5 + 0.75 * e + 0.25 * i);
        it.eta = -2.5 + 0.5 * e + 0.25 * i;
        it.phi = -2.0 + 0.4 * e + 0.1 * i;
        it.pair_d32[0] = -4.0 + 0.8 * e;
        it.pair_d32[1] = 4.0 - 0.5 * i;
        items.push_back(it);
      }

      t.Fill();
      if (e == 3 || e == 6) {
        t.FlushBaskets();
      }
    }

    t.Write();
    f.Close();
  }

  // Verify by reading back with ROOT 6.38 and printing ground truth for tests/tree_v05.rs
  {
    TFile fr(out_path, "READ");
    TTree* tr = static_cast<TTree*>(fr.Get("Events"));
    PackedStruct* ps_ptr = nullptr;
    std::vector<PackedItem>* items_ptr = nullptr;
    Float_t lf16p = 0, lf16r = 0;
    Double_t ld32p = 0, ld32r = 0;
    tr->SetBranchAddress("ps", &ps_ptr);
    tr->SetBranchAddress("items", &items_ptr);
    tr->SetBranchAddress("leaf_f16_plain", &lf16p);
    tr->SetBranchAddress("leaf_f16_range", &lf16r);
    tr->SetBranchAddress("leaf_d32_plain", &ld32p);
    tr->SetBranchAddress("leaf_d32_range", &ld32r);

    printf("Entries: %lld\n", tr->GetEntries());
    for (auto* obj : *tr->GetListOfBranches()) {
      auto* b = static_cast<TBranch*>(obj);
      printf("Branch %-16s write_baskets=%d\n", b->GetName(), b->GetWriteBasket());
    }
    for (Long64_t e = 0; e < tr->GetEntries(); ++e) {
      tr->GetEntry(e);
      printf("E%lld ps_f16: [%.9g, %.9g, %.9g, %.9g, %.9g]\n",
             e,
             static_cast<double>(ps_ptr->f16_plain),
             static_cast<double>(ps_ptr->f16_range12),
             static_cast<double>(ps_ptr->f16_pi),
             static_cast<double>(ps_ptr->f16_trunc10),
             static_cast<double>(ps_ptr->f16_trunc15));
      printf("E%lld ps_d32: [%.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %.17g]\n",
             e,
             static_cast<double>(ps_ptr->d32_plain),
             static_cast<double>(ps_ptr->d32_range16),
             static_cast<double>(ps_ptr->d32_range32),
             static_cast<double>(ps_ptr->d32_twopi),
             static_cast<double>(ps_ptr->d32_trunc14),
             static_cast<double>(ps_ptr->d32_trunc15),
             static_cast<double>(ps_ptr->d32_arr[0]),
             static_cast<double>(ps_ptr->d32_arr[1]));
      printf("E%lld flat_packed: [%.9g, %.9g, %.17g, %.17g]\n",
             e,
             static_cast<double>(lf16p),
             static_cast<double>(lf16r),
             ld32p,
             ld32r);
      printf("E%lld items(%zu):", e, items_ptr->size());
      for (const auto& it : *items_ptr) {
        printf(" (%.9g, %.9g, %.17g, %.17g, %.17g, %.17g)",
               static_cast<double>(it.pt),
               static_cast<double>(it.plain_f16),
               static_cast<double>(it.eta),
               static_cast<double>(it.phi),
               static_cast<double>(it.pair_d32[0]),
               static_cast<double>(it.pair_d32[1]));
      }
      printf("\n");
    }
    fr.Close();
  }
}
