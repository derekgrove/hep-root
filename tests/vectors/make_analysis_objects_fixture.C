// Write analysis_objects.root and analysis_objects_root_values.txt, the fixture of tests/objects_v05.rs.
//
// With ROOT 6.38 (6.38.04 wrote the committed files):
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/make_analysis_objects_fixture.C+
//   mv analysis_objects.root analysis_objects_root_values.txt <repo>/tests/vectors/
#include <cstdio>
#include <string>
#include <vector>

#include "Math/Vector4D.h"
#include "TAxis.h"
#include "TDirectory.h"
#include "TFile.h"
#include "TGraph2D.h"
#include "TGraph2DAsymmErrors.h"
#include "TGraph2DErrors.h"
#include "THashList.h"
#include "THn.h"
#include "THnSparse.h"
#include "TList.h"
#include "TLorentzVector.h"
#include "TMap.h"
#include "TMatrixD.h"
#include "TMatrixDSym.h"
#include "TMatrixF.h"
#include "TMatrixFSym.h"
#include "TNamed.h"
#include "TObjArray.h"
#include "TObjString.h"
#include "TParameter.h"
#include "TProfile3D.h"
#include "TTree.h"
#include "TVector3.h"
#include "TVectorD.h"
#include "TVectorF.h"

struct BaseTrack {
  Int_t track_id = 0;
  Double_t weight = 0.0;
  virtual ~BaseTrack() = default;
  ClassDef(BaseTrack, 1)
};

struct CustomTrack : public BaseTrack {
  Float_t charge = 0.0f;
  Double32_t d32_plain = 0.0;
  Double32_t d32_range = 0.0;      //[-10, 10, 12]
  Double32_t d32_trunc = 0.0;      //[0, 0, 10]
  Float16_t f16_plain = 0.0f;
  Float16_t f16_range = 0.0f;      //[-pi, pi, 16]
  Double32_t d32_arr[3] = {0, 0, 0}; //[-5, 5, 16]
  std::string label;
  ClassDefOverride(CustomTrack, 1)
};

struct ObjTrack : public TObject {
  Double_t eta = 0.0;
  Int_t pdg = 0;
  ClassDefOverride(ObjTrack, 1)
};

struct PtrPair {
  TObjString *first = nullptr;
  TObjString *second = nullptr;
  virtual ~PtrPair() = default;
  ClassDef(PtrPair, 1)
};

struct TrackBundle {
  std::vector<TLorentzVector> vlv;
  std::vector<TVector3> vv3;
  std::vector<CustomTrack> vtrack;
  std::vector<ObjTrack> vobj;
  ClassDef(TrackBundle, 1)
};

#ifdef __ROOTCLING__
#pragma link C++ class BaseTrack+;
#pragma link C++ class CustomTrack+;
#pragma link C++ class ObjTrack+;
#pragma link C++ class PtrPair+;
#pragma link C++ class TrackBundle+;
#pragma link C++ class std::vector<TLorentzVector>+;
#pragma link C++ class std::vector<TVector3>+;
#pragma link C++ class std::vector<CustomTrack>+;
#pragma link C++ class std::vector<ObjTrack>+;
#pragma link C++ class TParameter<unsigned int>+;
#pragma link C++ class TParameter<short>+;
#pragma link C++ class TParameter<unsigned short>+;
#pragma link C++ class TParameter<unsigned char>+;
#pragma link C++ class TParameter<ULong64_t>+;
#endif

static void write_file() {
  TH1::AddDirectory(kFALSE);
  TFile f("analysis_objects.root", "RECREATE");

  // 1. TParameter<T>
  {
    TDirectory *d = f.mkdir("params");
    d->cd();
    TParameter<double> p_d("p_double", -123.625);
    TParameter<float> p_f("p_float", 4.75f);
    TParameter<int> p_i("p_int", -42);
    TParameter<long> p_l("p_long", 1234567890L);
    TParameter<Long64_t> p_l64("p_long64", -9007199254740001LL);
    TParameter<bool> p_bt("p_bool_true", true);
    TParameter<bool> p_bf("p_bool_false", false);
    TParameter<unsigned int> p_u("p_uint", 3000000001u);
    TParameter<short> p_s("p_short", -32000);
    TParameter<unsigned short> p_us("p_ushort", 65000);
    TParameter<unsigned char> p_uc("p_uchar", 200);
    TParameter<ULong64_t> p_ul64("p_ulong64", 18000000000000000001ULL);
    p_d.Write();
    p_f.Write();
    p_i.Write();
    p_l.Write();
    p_l64.Write();
    p_bt.Write();
    p_bf.Write();
    p_u.Write();
    p_s.Write();
    p_us.Write();
    p_uc.Write();
    p_ul64.Write();
  }

  // 2. TObjString & TNamed
  {
    TDirectory *d = f.mkdir("meta");
    d->cd();
    TObjString os("hep-root v0.5 analysis fixture");
    os.SetUniqueID(42);
    os.Write("str");
    TNamed nm("meta_named", "descriptor title");
    nm.Write("named");
  }

  // 3. TVectorT, TMatrixT, TMatrixTSym
  {
    TDirectory *d = f.mkdir("linalg");
    d->cd();
    TVectorD vd(2, 5);
    vd[2] = 1.5;
    vd[3] = -2.25;
    vd[4] = 0.0;
    vd[5] = 8.125;
    vd.Write("vec_d");

    TVectorF vf(3);
    vf[0] = -0.5f;
    vf[1] = 3.25f;
    vf[2] = 7.5f;
    vf.Write("vec_f");

    TVectorD vempty;
    vempty.Write("vec_empty");

    TMatrixD md(1, 2, -1, 1);
    md(1, -1) = 1.0;
    md(1, 0) = 2.5;
    md(1, 1) = -3.25;
    md(2, -1) = 4.0;
    md(2, 0) = 5.5;
    md(2, 1) = 6.75;
    md.Write("mat_d");

    TMatrixF mf(3, 2);
    mf(0, 0) = 1.25f;
    mf(0, 1) = -2.5f;
    mf(1, 0) = 3.75f;
    mf(1, 1) = 0.0f;
    mf(2, 0) = -4.5f;
    mf(2, 1) = 8.0f;
    mf.Write("mat_f");

    TMatrixD mempty;
    mempty.Write("mat_empty");

    TMatrixDSym mds(1, 3);
    mds(1, 1) = 1.0;
    mds(1, 2) = -0.5;
    mds(1, 3) = 2.25;
    mds(2, 2) = 4.0;
    mds(2, 3) = 1.5;
    mds(3, 3) = 9.0;
    mds.Write("sym_d");

    TMatrixFSym mfs(3);
    mfs(0, 0) = 2.0f;
    mfs(0, 1) = 0.25f;
    mfs(0, 2) = -1.5f;
    mfs(1, 1) = 3.5f;
    mfs(1, 2) = 0.75f;
    mfs(2, 2) = 5.0f;
    mfs.Write("sym_f");

    TMatrixDSym sempty;
    sempty.Write("sym_empty");
  }

  // 4. TList, THashList, TObjArray, TMap
  {
    TDirectory *d = f.mkdir("colls");
    d->cd();

    TList tl;
    tl.SetName("sample_list");
    auto *shared = new TObjString("shared_tag");
    shared->SetUniqueID(7);
    tl.Add(shared, "opt_first");
    tl.Add(new TNamed("n_item", "named title"), "opt_second");
    tl.Add(new TParameter<double>("p_item", 9.5), "");
    tl.Add(shared, "opt_shared");
    tl.Write("list", TObject::kSingleKey);

    THashList hl;
    hl.SetName("sample_hash");
    hl.Add(new TObjString("h_one"), "h1");
    hl.Add(new TParameter<int>("h_two", -17), "h2");
    hl.Write("hashlist", TObject::kSingleKey);

    TObjArray oa(4, 1);
    oa.SetName("sample_array");
    oa.AddAt(new TObjString("slot_1"), 1);
    // slot 2 left nullptr
    oa.AddAt(new TNamed("slot_3", "third"), 3);
    oa.AddAt(new TParameter<bool>("slot_4", true), 4);
    oa.Write("objarray", TObject::kSingleKey);

    TMap tm;
    tm.SetName("sample_map");
    tm.Add(new TObjString("alpha"), new TObjString("val_alpha"));
    tm.Add(new TObjString("beta"), new TParameter<int>("p_beta", 314));
    tm.Add(new TObjString("gamma"), new TNamed("g_name", "g_title"));
    tm.Add(new TObjString("null_val"), nullptr);
    tm.Write("map", TObject::kSingleKey);
  }

  // 5. THnSparse*
  {
    TDirectory *d = f.mkdir("sparse");
    d->cd();

    // 2D THnSparseF with variable bin edges on axis 0, labels on axis 1, Sumw2
    Int_t nb2[2] = {3, 4};
    Double_t lo2[2] = {0.0, 0.0};
    Double_t hi2[2] = {6.0, 4.0};
    THnSparseF s2("s2d_f", "sparse 2d float", 2, nb2, lo2, hi2, 8);
    Double_t xedges[4] = {0.0, 1.0, 3.5, 6.0};
    s2.SetBinEdges(0, xedges);
    s2.GetAxis(0)->SetTitle("pt");
    s2.GetAxis(1)->SetTitle("cat");
    s2.GetAxis(1)->SetBinLabel(1, "low");
    s2.GetAxis(1)->SetBinLabel(4, "high");
    s2.Sumw2();
    Double_t p2[][2] = {{0.5, 0.5}, {0.5, 0.5}, {2.0, 3.5}, {-1.0, 2.5}, {7.0, 5.0}};
    Double_t w2[] = {1.5, 2.5, 4.0, 0.5, 3.25};
    for (int i = 0; i < 5; ++i) s2.Fill(p2[i], w2[i]);
    s2.Write();

    // 3D THnSparseI without Sumw2, nbins = {2, 6, 14} (exact 2^k - 2 bit-width boundaries!)
    Int_t nb3[3] = {2, 6, 14};
    Double_t lo3[3] = {0, 0, 0};
    Double_t hi3[3] = {2, 6, 14};
    THnSparseI s3("s3d_i", "sparse 3d int", 3, nb3, lo3, hi3, 4);
    Int_t c3[][3] = {{0, 0, 0}, {1, 2, 3}, {2, 6, 14}, {3, 7, 15}, {1, 5, 10}, {2, 1, 13}};
    for (int i = 0; i < 6; ++i) s3.SetBinContent(c3[i], (i + 1) * 3);
    s3.SetEntries(6);
    s3.Write();

    // 4D THnSparseD with chunkSize=4 (3 chunks!) and 1/2/3-byte axes (5, 300, 70000, 10)
    Int_t nb4[4] = {5, 300, 70000, 10};
    Double_t lo4[4] = {0, 0, 0, 0};
    Double_t hi4[4] = {5, 300, 70000, 10};
    THnSparseD s4("s4d_d", "sparse 4d multi-chunk", 4, nb4, lo4, hi4, 4);
    s4.Sumw2();
    Double_t p4_a[4] = {1.5, 250.5, 65540.5, 7.5};
    s4.Fill(p4_a, 2.5);
    s4.Fill(p4_a, 1.5);  // same bin twice!
    Double_t p4_uf[4] = {-1.0, 305.0, 0.5, 9.5};
    s4.Fill(p4_uf, 1.25);
    for (int i = 0; i < 9; ++i) {
      Double_t p[4] = {0.5 + (i % 5), 10.5 + i * 31.0, 100.5 + i * 7500.0, 0.5 + i};
      s4.Fill(p, 0.5 + 0.75 * i);
    }
    s4.Write();

    // 5D THnSparseD testing 254/255 boundary (8 vs 9 bits!) and > 4-byte coords
    Int_t nb5[5] = {254, 255, 3, 1000, 15};
    Double_t lo5[5] = {0, 0, 0, 0, 0};
    Double_t hi5[5] = {254, 255, 3, 1000, 15};
    THnSparseD s5("s5d_d", "sparse 5d boundary", 5, nb5, lo5, hi5, 3);
    s5.Sumw2();
    Int_t c5[][5] = {{0, 1, 2, 3, 4}, {255, 256, 4, 1001, 16}, {127, 254, 1, 512, 8}, {254, 0, 3, 999, 15}};
    for (int i = 0; i < 4; ++i) {
      Long64_t b = s5.GetBin(c5[i], kTRUE);
      s5.SetBinContent(b, 1.25 * (i + 1));
      s5.SetBinError2(b, 0.5 * (i + 1));
    }
    s5.SetEntries(4);
    s5.Write();

    THnSparseD sempty("s2d_empty", "empty sparse", 2, nb2, lo2, hi2, 8);
    sempty.Write();
  }

  // 6. THn*
  {
    TDirectory *d = f.mkdir("nd");
    d->cd();

    Int_t nb2[2] = {3, 2};
    Double_t lo2[2] = {0, 0};
    Double_t hi2[2] = {6, 4};
    THnD h2("h2_d", "dense 2d double", 2, nb2, lo2, hi2);
    Double_t xe[4] = {0.0, 1.0, 3.0, 6.0};
    h2.SetBinEdges(0, xe);
    h2.GetAxis(0)->SetTitle("x_nd");
    h2.GetAxis(1)->SetTitle("y_nd");
    h2.Sumw2();
    Double_t pts2[][2] = {{0.5, 0.5}, {0.5, 0.5}, {2.0, 3.0}, {-1.0, 5.0}};
    Double_t ws2[] = {2.0, 3.5, 1.25, 4.0};
    for (int i = 0; i < 4; ++i) h2.Fill(pts2[i], ws2[i]);
    h2.Write();

    Int_t nb3[3] = {2, 3, 2};
    Double_t lo3[3] = {0, 0, 0};
    Double_t hi3[3] = {2, 3, 2};
    THnF h3("h3_f", "dense 3d float", 3, nb3, lo3, hi3);
    Double_t pts3[][3] = {{0.5, 0.5, 0.5}, {1.5, 2.5, 1.5}, {0.5, 1.5, 1.5}, {-0.5, 3.5, 2.5}};
    for (int i = 0; i < 4; ++i) h3.Fill(pts3[i], 1.5 + i);
    h3.Write();

    THnI h2i("h2_i", "dense 2d int", 2, nb2, lo2, hi2);
    Double_t p2i[2] = {1.5, 1.5};
    h2i.Fill(p2i, 5.0);
    h2i.Fill(p2i, 2.0);
    h2i.Write();

    THnD h2e("h2_empty", "empty dense", 2, nb2, lo2, hi2);
    h2e.Write();
  }

  // 7. TProfile3D
  {
    TDirectory *d = f.mkdir("profiles3d");
    d->cd();
    const char *names[4] = {"mean", "s_w", "i", "g_w"};
    const char *opts[4] = {"", "s", "i", "g"};
    bool weighted[4] = {false, true, false, true};
    for (int m = 0; m < 4; ++m) {
      TProfile3D p(names[m], Form("profile3d %s", names[m]), 2, 0, 2, 2, 0, 2, 2, 0, 2, opts[m]);
      if (m == 1) p.BuildOptions(-5.0, 25.0, opts[m]);
      for (int ix = 0; ix < 4; ++ix)
        for (int iy = 0; iy < 4; ++iy)
          for (int iz = 0; iz < 4; ++iz)
            for (int k = 0; k < (ix + iy + iz) % 3; ++k) {
              double t = (ix == 1 && iy == 1 && iz == 1) ? 4.0 : 1.0 + k + 0.5 * ix - 0.25 * iy + iz;
              if (weighted[m])
                p.Fill(-0.5 + ix, -0.5 + iy, -0.5 + iz, t, 0.5 + 0.5 * k + 0.25 * ix);
              else
                p.Fill(-0.5 + ix, -0.5 + iy, -0.5 + iz, t);
            }
      p.Write();
    }
  }

  // 8. TGraph2D, TGraph2DErrors, TGraph2DAsymmErrors
  {
    TDirectory *d = f.mkdir("graphs2d");
    d->cd();

    TGraph2D g2(5);
    g2.SetNameTitle("plain", "plain 2d graph");
    for (int i = 0; i < 5; ++i) g2.SetPoint(i, -1.0 + 0.75 * i, 2.0 - 0.5 * i, 0.25 * i * i - 1.0);
    g2.SetMinimum(-2.5);
    g2.SetMaximum(12.0);
    g2.Write();

    TGraph2D g2_empty;
    g2_empty.SetNameTitle("empty", "empty 2d graph");
    g2_empty.Write();

    TGraph2DErrors g2e(4);
    g2e.SetNameTitle("errors", "2d graph with errors");
    for (int i = 0; i < 4; ++i) {
      g2e.SetPoint(i, 1.0 + i, -2.0 + 1.5 * i, 3.0 + 0.5 * i);
      g2e.SetPointError(i, 0.1 * (i + 1), 0.2 * (i + 1), 0.3 * (i + 1));
    }
    g2e.Write();

    TGraph2DAsymmErrors g2a(4);
    g2a.SetNameTitle("asymm", "2d graph asymmetric errors");
    for (int i = 0; i < 4; ++i) {
      g2a.SetPoint(i, 0.5 * i, 1.0 + i, -1.0 + 2.0 * i);
      g2a.SetPointError(i, 0.1 + 0.05 * i, 0.2 + 0.05 * i, 0.3 + 0.05 * i, 0.4 + 0.05 * i, 0.5 + 0.05 * i, 0.6 + 0.05 * i);
    }
    g2a.Write();
  }

  // 9. TKey custom streamed bundle (member-wise STL with base classes + Double32_t/Float16_t ranges)
  {
    f.cd();
    TrackBundle bundle;
    for (int i = 0; i < 3; ++i) {
      bundle.vlv.emplace_back(1.0 + i, -2.0 + i, 3.5 + i, 10.0 + i);
      bundle.vv3.emplace_back(0.25 + i, -0.5 + i, 1.75 + i);
      CustomTrack ct;
      ct.track_id = 100 + i;
      ct.weight = 1.25 * (i + 1);
      ct.charge = (i % 2 == 0) ? 1.0f : -1.0f;
      ct.d32_plain = 3.125 + i;
      ct.d32_range = -4.5 + 3.0 * i;
      ct.d32_trunc = -3.75 + 2.0 * i;
      ct.f16_plain = -0.9f + 1.05f * i;
      ct.f16_range = -1.5f + 1.2f * i;
      ct.d32_arr[0] = -3.0 + i;
      ct.d32_arr[1] = -0.9 + 0.5 * i;
      ct.d32_arr[2] = 1.2 + 0.5 * i;
      ct.label = std::string("bundle_") + std::to_string(i);
      bundle.vtrack.push_back(ct);

      ObjTrack ot;
      ot.eta = -1.25 + 0.75 * i;
      ot.pdg = (i % 2 == 0) ? 11 : -13;
      bundle.vobj.push_back(ot);
    }
    f.WriteObject(&bundle, "track_bundle");
  }

  // 10. TTree with unsplit objects & std::vector<Object> spanning multiple baskets
  {
    f.cd();
    TTree tree("events", "unsplit object branches");
    TLorentzVector lv;
    TVector3 v3;
    ROOT::Math::PtEtaPhiMVector p4;
    ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiM4D<double>> p4d;
    CustomTrack track;
    std::vector<TLorentzVector> vlv;
    std::vector<TVector3> vv3;
    std::vector<CustomTrack> vtrack;
    std::vector<ObjTrack> vobj;
    PtrPair ptrs;

    // Default split level for TLorentzVector/TVector3 auto-falls back to unsplit TBranchElement (fType=-1).
    tree.Branch("lv", &lv, 512);
    tree.Branch("v3", &v3, 512);
    tree.Branch("p4", &p4, 512, 0);
    tree.Branch("p4d", &p4d, 512, 0);
    tree.Branch("track", &track, 512, 0);
    tree.Branch("vlv", &vlv, 512, 0);
    tree.Branch("vv3", &vv3, 512, 0);
    tree.Branch("vtrack", &vtrack, 512, 0);
    tree.Branch("vobj", &vobj, 512, 0);
    tree.Branch("ptrs", &ptrs, 512, 0);

    for (int i = 0; i < 12; ++i) {
      lv.SetPxPyPzE(1.0 + 0.5 * i, -2.0 + 0.25 * i, 3.0 + i, 15.0 + i);
      v3.SetXYZ(-0.5 + 0.25 * i, 1.5 - 0.5 * i, 2.0 + 0.75 * i);
      p4.SetCoordinates(25.0 + 2.0 * i, -1.2 + 0.2 * i, -2.5 + 0.4 * i, 0.105658);
      p4d.SetCoordinates(30.0 + 1.5 * i, 0.8 - 0.15 * i, 1.5 - 0.25 * i, 0.511);

      track.track_id = 1000 + i;
      track.weight = 0.5 + 0.25 * i;
      track.charge = (i % 2 == 0) ? 1.0f : -1.0f;
      track.d32_plain = -5.5 + 1.25 * i;
      track.d32_range = -8.0 + 1.4 * i;
      track.d32_trunc = -3.75 + 0.85 * i;
      track.f16_plain = -2.5f + 0.45f * i;
      track.f16_range = -2.8f + 0.48f * i;
      track.d32_arr[0] = -4.0 + 0.6 * i;
      track.d32_arr[1] = 0.1 * i;
      track.d32_arr[2] = 4.0 - 0.5 * i;
      track.label = std::string("ev_") + std::to_string(i);

      vlv.clear();
      vv3.clear();
      vtrack.clear();
      vobj.clear();
      int count = i % 4;  // includes 0-element (empty) entries!
      for (int j = 0; j < count; ++j) {
        vlv.emplace_back(1.0 + i + j, -0.5 * j, 2.0 * j, 8.0 + i + j);
        vv3.emplace_back(0.25 * (i + j), -0.5 * (j + 1), 1.5 * j);
        CustomTrack ct = track;
        ct.track_id += (j + 1) * 100;
        ct.charge = (j % 2 == 0) ? -1.0f : 1.0f;
        ct.d32_range = -6.0 + 2.0 * j + 0.2 * i;
        ct.label = std::string("tr_") + std::to_string(i) + "_" + std::to_string(j);
        vtrack.push_back(ct);

        ObjTrack ot;
        ot.eta = -2.0 + 0.5 * i + 0.25 * j;
        ot.pdg = 211 * ((j % 2 == 0) ? 1 : -1);
        vobj.push_back(ot);
      }

      TObjString s1(Form("p1_%d", i));
      TObjString s2(Form("p2_%d", i));
      ptrs.first = &s1;
      ptrs.second = &s2;

      tree.Fill();
    }
    tree.Write();
  }

  f.Close();
}

static void dump_reference_values() {
  FILE *out = std::fopen("analysis_objects_root_values.txt", "w");
  TFile f("analysis_objects.root", "READ");

  // 1. TParameter
  auto dump_p_f = [&](const char *path) {
    auto *p = f.Get<TParameter<double>>(path);
    if (p) {
      std::fprintf(out, "param %s %s %.17g\n", path, p->GetName(), p->GetVal());
      return;
    }
    auto *pf = f.Get<TParameter<float>>(path);
    if (pf) std::fprintf(out, "param %s %s %.17g\n", path, pf->GetName(), (double)pf->GetVal());
  };
  dump_p_f("params/p_double");
  dump_p_f("params/p_float");
  if (auto *p = f.Get<TParameter<int>>("params/p_int")) std::fprintf(out, "param params/p_int %s %d\n", p->GetName(), p->GetVal());
  if (auto *p = f.Get<TParameter<long>>("params/p_long")) std::fprintf(out, "param params/p_long %s %ld\n", p->GetName(), p->GetVal());
  if (auto *p = f.Get<TParameter<Long64_t>>("params/p_long64")) std::fprintf(out, "param params/p_long64 %s %lld\n", p->GetName(), p->GetVal());
  if (auto *p = f.Get<TParameter<bool>>("params/p_bool_true")) std::fprintf(out, "param params/p_bool_true %s %d\n", p->GetName(), (int)p->GetVal());
  if (auto *p = f.Get<TParameter<bool>>("params/p_bool_false")) std::fprintf(out, "param params/p_bool_false %s %d\n", p->GetName(), (int)p->GetVal());
  if (auto *p = f.Get<TParameter<unsigned int>>("params/p_uint")) std::fprintf(out, "param params/p_uint %s %u\n", p->GetName(), p->GetVal());
  if (auto *p = f.Get<TParameter<short>>("params/p_short")) std::fprintf(out, "param params/p_short %s %d\n", p->GetName(), (int)p->GetVal());
  if (auto *p = f.Get<TParameter<unsigned short>>("params/p_ushort")) std::fprintf(out, "param params/p_ushort %s %u\n", p->GetName(), (unsigned)p->GetVal());
  if (auto *p = f.Get<TParameter<unsigned char>>("params/p_uchar")) std::fprintf(out, "param params/p_uchar %s %u\n", p->GetName(), (unsigned)p->GetVal());
  if (auto *p = f.Get<TParameter<ULong64_t>>("params/p_ulong64")) std::fprintf(out, "param params/p_ulong64 %s %llu\n", p->GetName(), p->GetVal());

  // 2. TVectorT & TMatrixT & TMatrixTSym
  if (auto *v = f.Get<TVectorD>("linalg/vec_d")) {
    std::fprintf(out, "vector linalg/vec_d %d %d", v->GetLwb(), v->GetNrows());
    for (int i = 0; i < v->GetNrows(); ++i) std::fprintf(out, " %.17g", v->GetMatrixArray()[i]);
    std::fprintf(out, "\n");
  }
  if (auto *v = f.Get<TVectorF>("linalg/vec_f")) {
    std::fprintf(out, "vector linalg/vec_f %d %d", v->GetLwb(), v->GetNrows());
    for (int i = 0; i < v->GetNrows(); ++i) std::fprintf(out, " %.17g", (double)v->GetMatrixArray()[i]);
    std::fprintf(out, "\n");
  }
  auto dump_mat = [&](const char *path, const TMatrixTBase<double> *m) {
    std::fprintf(out, "matrix %s %d %d %d %d %.17g", path, m->GetNrows(), m->GetNcols(), m->GetRowLwb(), m->GetColLwb(), m->GetTol());
    const double *a = m->GetMatrixArray();
    for (int i = 0; i < m->GetNoElements(); ++i) std::fprintf(out, " %.17g", a[i]);
    std::fprintf(out, "\n");
  };
  auto dump_matf = [&](const char *path, const TMatrixTBase<float> *m) {
    std::fprintf(out, "matrix %s %d %d %d %d %.17g", path, m->GetNrows(), m->GetNcols(), m->GetRowLwb(), m->GetColLwb(), (double)m->GetTol());
    const float *a = m->GetMatrixArray();
    for (int i = 0; i < m->GetNoElements(); ++i) std::fprintf(out, " %.17g", (double)a[i]);
    std::fprintf(out, "\n");
  };
  dump_mat("linalg/mat_d", f.Get<TMatrixD>("linalg/mat_d"));
  dump_matf("linalg/mat_f", f.Get<TMatrixF>("linalg/mat_f"));
  dump_mat("linalg/sym_d", f.Get<TMatrixDSym>("linalg/sym_d"));
  dump_matf("linalg/sym_f", f.Get<TMatrixFSym>("linalg/sym_f"));

  // 3. THnSparse*
  for (const char *path : {"sparse/s2d_f", "sparse/s3d_i", "sparse/s4d_d", "sparse/s5d_d", "sparse/s2d_empty"}) {
    auto *hs = f.Get<THnSparse>(path);
    std::fprintf(out, "sparse_meta %s %d %lld %.17g %.17g %.17g\n", path, hs->GetNdimensions(), hs->GetNbins(), hs->GetEntries(), hs->GetSumw(), hs->GetSumw2());
    std::vector<Int_t> coord(hs->GetNdimensions());
    for (Long64_t b = 0; b < hs->GetNbins(); ++b) {
      double val = hs->GetBinContent(b, coord.data());
      double err2 = hs->GetCalculateErrors() ? hs->GetBinError2(b) : -1.0;
      std::fprintf(out, "sparse_bin %s %lld %.17g %.17g", path, b, val, err2);
      for (int d = 0; d < hs->GetNdimensions(); ++d) std::fprintf(out, " %d", coord[d]);
      std::fprintf(out, "\n");
    }
  }

  // 4. THn*
  for (const char *path : {"nd/h2_d", "nd/h3_f", "nd/h2_i", "nd/h2_empty"}) {
    auto *hn = f.Get<THn>(path);
    std::fprintf(out, "nd_meta %s %d %lld %.17g %.17g %.17g\n", path, hn->GetNdimensions(), hn->GetNbins(), hn->GetEntries(), hn->GetSumw(), hn->GetSumw2());
    for (Long64_t b = 0; b < hn->GetNbins(); ++b) {
      double val = hn->GetBinContent(b);
      double err2 = hn->GetCalculateErrors() ? hn->GetBinError2(b) : -1.0;
      if (val != 0.0 || (err2 > 0.0)) {
        std::fprintf(out, "nd_bin %s %lld %.17g %.17g\n", path, b, val, err2);
      }
    }
  }

  // 5. TProfile3D
  for (const char *name : {"mean", "s_w", "i", "g_w"}) {
    TString path = TString("profiles3d/") + name;
    auto *p = f.Get<TProfile3D>(path);
    std::fprintf(out, "profile3d_meta %s %.17g %.17g\n", path.Data(), p->GetTmin(), p->GetTmax());
    for (int cell = 0; cell < p->GetNcells(); ++cell) {
      std::fprintf(out, "profile3d %s %d %.17g %.17g %.17g\n", path.Data(), cell, p->GetBinContent(cell), p->GetBinError(cell),
                   p->GetBinEffectiveEntries(cell));
    }
  }

  // 6. TGraph2D*
  for (const char *name : {"plain", "empty", "errors", "asymm"}) {
    TString path = TString("graphs2d/") + name;
    auto *g = f.Get<TGraph2D>(path);
    std::fprintf(out, "graph2d %s %d %.17g %.17g\n", path.Data(), g->GetN(), g->GetMinimum(), g->GetMaximum());
    auto *ga = dynamic_cast<TGraph2DAsymmErrors *>(g);
    for (int i = 0; i < g->GetN(); ++i) {
      double exl = ga ? ga->GetErrorXlow(i) : g->GetErrorX(i);
      double exh = ga ? ga->GetErrorXhigh(i) : g->GetErrorX(i);
      double eyl = ga ? ga->GetErrorYlow(i) : g->GetErrorY(i);
      double eyh = ga ? ga->GetErrorYhigh(i) : g->GetErrorY(i);
      double ezl = ga ? ga->GetErrorZlow(i) : g->GetErrorZ(i);
      double ezh = ga ? ga->GetErrorZhigh(i) : g->GetErrorZ(i);
      std::fprintf(out, "point2d %s %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", path.Data(), i, g->GetX()[i], g->GetY()[i],
                   g->GetZ()[i], exl, exh, eyl, eyh, ezl, ezh);
    }
  }

  // 7. TrackBundle TKey (verifying exact quantized Double32_t / Float16_t read back by ROOT!)
  if (auto *b = f.Get<TrackBundle>("track_bundle")) {
    for (size_t i = 0; i < b->vtrack.size(); ++i) {
      const auto &t = b->vtrack[i];
      std::fprintf(out, "bundle_track %zu %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %s\n", i, t.track_id, t.weight,
                   (double)t.charge, (double)t.d32_plain, (double)t.d32_range, (double)t.d32_trunc, (double)t.f16_plain, (double)t.f16_range,
                   (double)t.d32_arr[0], (double)t.d32_arr[1], (double)t.d32_arr[2], t.label.c_str());
    }
  }

  // 8. TTree entries read back by ROOT 6.38!
  if (auto *tree = f.Get<TTree>("events")) {
    TLorentzVector *lv = nullptr;
    TVector3 *v3 = nullptr;
    ROOT::Math::PtEtaPhiMVector *p4 = nullptr;
    ROOT::Math::LorentzVector<ROOT::Math::PtEtaPhiM4D<double>> *p4d = nullptr;
    CustomTrack *track = nullptr;
    std::vector<TLorentzVector> *vlv = nullptr;
    std::vector<TVector3> *vv3 = nullptr;
    std::vector<CustomTrack> *vtrack = nullptr;
    std::vector<ObjTrack> *vobj = nullptr;
    PtrPair *ptrs = nullptr;

    tree->SetBranchAddress("lv", &lv);
    tree->SetBranchAddress("v3", &v3);
    tree->SetBranchAddress("p4", &p4);
    tree->SetBranchAddress("p4d", &p4d);
    tree->SetBranchAddress("track", &track);
    tree->SetBranchAddress("vlv", &vlv);
    tree->SetBranchAddress("vv3", &vv3);
    tree->SetBranchAddress("vtrack", &vtrack);
    tree->SetBranchAddress("vobj", &vobj);
    tree->SetBranchAddress("ptrs", &ptrs);

    for (Long64_t i = 0; i < tree->GetEntries(); ++i) {
      tree->GetEntry(i);
      std::fprintf(out, "tree_lv %lld %.17g %.17g %.17g %.17g\n", i, lv->Px(), lv->Py(), lv->Pz(), lv->E());
      std::fprintf(out, "tree_v3 %lld %.17g %.17g %.17g\n", i, v3->X(), v3->Y(), v3->Z());
      std::fprintf(out, "tree_p4 %lld %.17g %.17g %.17g %.17g\n", i, p4->Pt(), p4->Eta(), p4->Phi(), p4->M());
      std::fprintf(out, "tree_p4d %lld %.17g %.17g %.17g %.17g\n", i, p4d->Pt(), p4d->Eta(), p4d->Phi(), p4d->M());
      std::fprintf(out, "tree_track %lld %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %s\n", i, track->track_id, track->weight,
                   (double)track->charge, (double)track->d32_plain, (double)track->d32_range, (double)track->d32_trunc, (double)track->f16_plain,
                   (double)track->f16_range, (double)track->d32_arr[0], (double)track->d32_arr[1], (double)track->d32_arr[2], track->label.c_str());
      std::fprintf(out, "tree_vlv %lld %zu", i, vlv->size());
      for (const auto &v : *vlv) std::fprintf(out, " %.17g %.17g %.17g %.17g", v.Px(), v.Py(), v.Pz(), v.E());
      std::fprintf(out, "\n");
      std::fprintf(out, "tree_vv3 %lld %zu", i, vv3->size());
      for (const auto &v : *vv3) std::fprintf(out, " %.17g %.17g %.17g", v.X(), v.Y(), v.Z());
      std::fprintf(out, "\n");
      std::fprintf(out, "tree_vtrack %lld %zu", i, vtrack->size());
      for (const auto &t : *vtrack) {
        std::fprintf(out, " %d %.17g %.17g %s", t.track_id, (double)t.charge, (double)t.d32_range, t.label.c_str());
      }
      std::fprintf(out, "\n");
      std::fprintf(out, "tree_vobj %lld %zu", i, vobj->size());
      for (const auto &o : *vobj) std::fprintf(out, " %.17g %d", o.eta, o.pdg);
      std::fprintf(out, "\n");
      std::fprintf(out, "tree_ptrs %lld %s %s\n", i, ptrs->first->GetString().Data(), ptrs->second->GetString().Data());
    }
  }

  f.Close();
  std::fclose(out);
}

void make_analysis_objects_fixture() {
  write_file();
  dump_reference_values();
}
