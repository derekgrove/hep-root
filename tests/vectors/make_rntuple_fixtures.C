// Writes the RNTuple fixtures of tests/rntuple.rs with ROOT 6.38 (format 1.0), from synthetic values: entry i of
// each field is a formula of i, the same formula the tests assert. Compiled with ACLiC, for the dictionaries of the
// classes below:
//
//   root -l -b -q -e 'gSystem->SetBuildDir("<build directory for ACLiC>", true)' 'make_rntuple_fixtures.C+("<output directory>")'
//
// The files are those tests/vectors/README.md describes: rntuple_types.root, rntuple_encodings.root,
// rntuple_codecs.root, rntuple_extension.root, rntuple_projected.root, rntuple_representations.root,
// rntuple_empty.root, rntuple_streamer.root, rntuple_chunked.root.

#include <ROOT/RField.hxx>
#include <ROOT/RNTupleModel.hxx>
#include <ROOT/RNTupleTypes.hxx>
#include <ROOT/RNTupleWriteOptions.hxx>
#include <ROOT/RNTupleWriter.hxx>
#include <ROOT/RVec.hxx>
#include <TFile.h>
#include <TSystem.h>

#include <array>
#include <atomic>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

struct Point {
   float x = 0;
   double y = 0;
   std::string label;
};

struct Base {
   std::int32_t a = 0;
   float b = 0;
};

struct Derived : Base {
   std::int32_t d = 0;
};

struct Empty {};

struct Jet {
   float pt = 0;
   float eta = 0;
};

/// Stored by the ROOT streamer (a field of this class is an RStreamerField).
struct Streamed {
   std::int32_t a = 0;
   std::vector<std::int32_t> v;
};

enum class Color : std::int16_t { kRed = 1, kGreen = 2, kBlue = 3 };

#ifdef __ROOTCLING__
// Sets and maps are read and written through collection proxies, which need their dictionaries.
#pragma link C++ class std::set<std::int32_t>+;
#pragma link C++ class std::map<std::int32_t, float>+;
#endif

namespace {

std::string Path(const std::string &dir, const char *name)
{
   return dir + "/" + name;
}

/// Small pages, so that every column of a cluster of 10 entries holds several.
ROOT::RNTupleWriteOptions SmallPages(std::uint32_t compression)
{
   ROOT::RNTupleWriteOptions options;
   options.SetCompression(compression);
   options.SetInitialUnzippedPageSize(16);
   options.SetMaxUnzippedPageSize(64);
   return options;
}

/// Every type, 30 entries in clusters of 10, the last cluster in a second cluster group; zstd, small pages.
void Types(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   auto b = model->MakeField<bool>("b");
   auto c = model->MakeField<char>("c");
   auto i8 = model->MakeField<std::int8_t>("i8");
   auto u8 = model->MakeField<std::uint8_t>("u8");
   auto i16 = model->MakeField<std::int16_t>("i16");
   auto u16 = model->MakeField<std::uint16_t>("u16");
   auto i32 = model->MakeField<std::int32_t>("i32");
   auto u32 = model->MakeField<std::uint32_t>("u32");
   auto i64 = model->MakeField<std::int64_t>("i64");
   auto u64 = model->MakeField<std::uint64_t>("u64");
   auto f = model->MakeField<float>("f");
   auto d = model->MakeField<double>("d");
   auto by = model->MakeField<std::byte>("by");
   auto constant = model->MakeField<std::int32_t>("constant");
   auto s = model->MakeField<std::string>("s");
   auto vf = model->MakeField<std::vector<float>>("vf");
   auto rv = model->MakeField<ROOT::RVec<std::int32_t>>("rv");
   auto vv = model->MakeField<std::vector<std::vector<std::int16_t>>>("vv");
   auto vs = model->MakeField<std::vector<std::string>>("vs");
   auto arr = model->MakeField<std::array<float, 3>>("arr");
   auto av = model->MakeField<std::array<std::vector<std::int32_t>, 2>>("av");
   auto bits = model->MakeField<std::bitset<10>>("bits");
   auto at = model->MakeField<std::atomic<std::int32_t>>("at");
   auto color = model->MakeField<Color>("color");
   auto pr = model->MakeField<std::pair<std::int32_t, std::string>>("pr");
   auto tp = model->MakeField<std::tuple<std::int8_t, double, std::string>>("tp");
   auto opt = model->MakeField<std::optional<double>>("opt");
   auto optstr = model->MakeField<std::optional<std::string>>("optstr");
   auto up = model->MakeField<std::unique_ptr<std::int32_t>>("up");
   auto var = model->MakeField<std::variant<std::int32_t, std::string, double>>("var");
   auto vvar = model->MakeField<std::vector<std::variant<std::int32_t, float>>>("vvar");
   auto point = model->MakeField<Point>("point");
   auto derived = model->MakeField<Derived>("derived");
   auto empty = model->MakeField<Empty>("empty");
   auto points = model->MakeField<std::vector<Point>>("points");
   auto set = model->MakeField<std::set<std::int32_t>>("set");
   auto map = model->MakeField<std::map<std::int32_t, float>>("map");

   auto writer = ROOT::RNTupleWriter::Recreate(std::move(model), "types", Path(dir, "rntuple_types.root"), SmallPages(505));
   for (int i = 0; i < 30; ++i) {
      *b = i % 3 == 0;
      *c = static_cast<char>('a' + i % 26);
      *i8 = static_cast<std::int8_t>(i - 15);
      *u8 = static_cast<std::uint8_t>(200 + i);
      *i16 = static_cast<std::int16_t>(-1000 * i);
      *u16 = static_cast<std::uint16_t>(60000 + i);
      *i32 = -100000 * i;
      *u32 = 4000000000u + i;
      *i64 = -(std::int64_t{1} << 40) * i;
      *u64 = (std::uint64_t{1} << 63) + i;
      *f = i * 0.5f;
      *d = i / 4.0;
      *by = static_cast<std::byte>(i);
      *constant = 7;
      *s = std::string(i % 4, static_cast<char>('a' + i % 26));
      vf->clear();
      for (int k = 0; k < i % 4; ++k)
         vf->push_back(i + 0.25f * k);
      rv->clear();
      for (int k = 0; k < i % 3; ++k)
         rv->push_back(10 * i + k);
      vv->clear();
      for (int k = 0; k < i % 3; ++k) {
         vv->emplace_back();
         for (int m = 0; m < k + 1; ++m)
            vv->back().push_back(static_cast<std::int16_t>(i * 100 + 10 * k + m));
      }
      vs->clear();
      for (int k = 0; k < i % 3; ++k)
         vs->push_back("e" + std::to_string(i) + "_" + std::to_string(k));
      *arr = {float(i), i + 0.5f, -float(i)};
      (*av)[0].assign(i % 2, i);
      (*av)[1].assign(i % 3, -i);
      *bits = std::bitset<10>(i * 37);
      at->store(i * 7);
      *color = static_cast<Color>(i % 3 + 1);
      *pr = {i, "p" + std::to_string(i)};
      *tp = {static_cast<std::int8_t>(i), -i * 1.5, std::string(i % 3, 't')};
      if (i % 2)
         *opt = i * 1.25;
      else
         opt->reset();
      if (i % 4 == 1)
         *optstr = "o" + std::to_string(i);
      else
         optstr->reset();
      if (i % 3 == 0)
         *up = std::make_unique<std::int32_t>(i);
      else
         up->reset();
      if (i % 3 == 0)
         *var = std::int32_t(i);
      else if (i % 3 == 1)
         *var = "v" + std::to_string(i);
      else
         *var = i + 0.5;
      vvar->clear();
      for (int k = 0; k < i % 4; ++k) {
         if (k % 2 == 0)
            vvar->emplace_back(std::int32_t(i + k));
         else
            vvar->emplace_back(float(k * 0.5f));
      }
      *point = Point{float(i), -double(i), "pt" + std::to_string(i)};
      derived->a = i;
      derived->b = i * 0.5f;
      derived->d = -i;
      points->clear();
      for (int k = 0; k < i % 3; ++k)
         points->push_back(Point{float(k), double(i), std::string(k, 'q')});
      set->clear();
      for (int k = 0; k < i % 3; ++k)
         set->insert(k * (i + 1));
      map->clear();
      for (int k = 0; k < i % 3; ++k)
         (*map)[k] = k * 0.5f;
      writer->Fill();
      if (i == 9)
         writer->CommitCluster();
      if (i == 19)
         writer->CommitCluster(true);
   }
}

/// Every column encoding a writer chooses, 40 entries in clusters of 20; uncompressed, so that the tests can find
/// the bytes of each page. The second RNTuple is written without page checksums.
void Encodings(const std::string &dir)
{
   auto file = std::unique_ptr<TFile>(TFile::Open(Path(dir, "rntuple_encodings.root").c_str(), "RECREATE"));
   for (bool checksums : {true, false}) {
      auto model = ROOT::RNTupleModel::Create();
      auto field = [&](auto f, ROOT::ENTupleColumnType type) {
         f->SetColumnRepresentatives({{type}});
         model->AddField(std::move(f));
      };
      using T = ROOT::ENTupleColumnType;
      field(std::make_unique<ROOT::RField<std::int32_t>>("i32"), T::kInt32);
      field(std::make_unique<ROOT::RField<std::int32_t>>("i32split"), T::kSplitInt32);
      field(std::make_unique<ROOT::RField<std::uint16_t>>("u16"), T::kUInt16);
      field(std::make_unique<ROOT::RField<std::uint16_t>>("u16split"), T::kSplitUInt16);
      field(std::make_unique<ROOT::RField<std::int64_t>>("i64"), T::kInt64);
      field(std::make_unique<ROOT::RField<std::int64_t>>("i64split"), T::kSplitInt64);
      field(std::make_unique<ROOT::RField<std::uint64_t>>("u64split"), T::kSplitUInt64);
      field(std::make_unique<ROOT::RField<float>>("f32"), T::kReal32);
      field(std::make_unique<ROOT::RField<double>>("f64"), T::kReal64);
      field(std::make_unique<ROOT::RField<double>>("f64split"), T::kSplitReal64);
      field(std::make_unique<ROOT::RField<double>>("f64as32"), T::kSplitReal32);
      field(std::make_unique<ROOT::RField<std::vector<float>>>("v64"), T::kIndex64);
      field(std::make_unique<ROOT::RField<std::vector<float>>>("v32"), T::kIndex32);
      field(std::make_unique<ROOT::RField<std::vector<float>>>("v32split"), T::kSplitIndex32);
      auto half = std::make_unique<ROOT::RField<float>>("half");
      half->SetHalfPrecision();
      model->AddField(std::move(half));
      auto dhalf = std::make_unique<ROOT::RField<double>>("dhalf");
      dhalf->SetHalfPrecision();
      model->AddField(std::move(dhalf));
      for (int bits : {10, 12, 31}) {
         auto trunc = std::make_unique<ROOT::RField<float>>("trunc" + std::to_string(bits));
         trunc->SetTruncated(bits);
         model->AddField(std::move(trunc));
      }
      for (int bits : {1, 8, 20, 32}) {
         auto quant = std::make_unique<ROOT::RField<float>>("quant" + std::to_string(bits));
         quant->SetQuantized(-10, 10, bits);
         model->AddField(std::move(quant));
      }
      auto dquant = std::make_unique<ROOT::RField<double>>("dquant");
      dquant->SetQuantized(0, 1000, 24);
      model->AddField(std::move(dquant));
      auto d32 = std::make_unique<ROOT::RField<double>>("d32");
      d32->SetDouble32();
      model->AddField(std::move(d32));

      ROOT::RNTupleWriteOptions options = SmallPages(0);
      options.SetEnablePageChecksums(checksums);
      auto writer = ROOT::RNTupleWriter::Append(std::move(model), checksums ? "encodings" : "nochecksums", *file, options);
      auto entry = writer->CreateEntry();
      for (int i = 0; i < 40; ++i) {
         const int sign = i % 2 ? -1 : 1;
         *entry->GetPtr<std::int32_t>("i32") = sign * i * 1000;
         *entry->GetPtr<std::int32_t>("i32split") = sign * i * 1000;
         *entry->GetPtr<std::uint16_t>("u16") = 65535 - i;
         *entry->GetPtr<std::uint16_t>("u16split") = 65535 - i;
         *entry->GetPtr<std::int64_t>("i64") = sign * (std::int64_t{1} << 50) * i;
         *entry->GetPtr<std::int64_t>("i64split") = sign * (std::int64_t{1} << 50) * i;
         *entry->GetPtr<std::uint64_t>("u64split") = ~std::uint64_t{0} - i;
         *entry->GetPtr<float>("f32") = sign * i * 0.125f;
         *entry->GetPtr<double>("f64") = sign * i / 3.0;
         *entry->GetPtr<double>("f64split") = sign * i / 3.0;
         *entry->GetPtr<double>("f64as32") = sign * i * 0.25;
         for (const char *name : {"v64", "v32", "v32split"}) {
            auto v = entry->GetPtr<std::vector<float>>(name);
            v->assign(i % 5, i * 0.5f);
         }
         *entry->GetPtr<float>("half") = sign * i * 0.375f;
         *entry->GetPtr<double>("dhalf") = sign * i * 0.375;
         for (const char *name : {"trunc10", "trunc12", "trunc31"})
            *entry->GetPtr<float>(name) = sign * (i + 1) / 7.0f;
         for (const char *name : {"quant1", "quant8", "quant20", "quant32"})
            *entry->GetPtr<float>(name) = -10 + i * 0.5f;
         *entry->GetPtr<double>("dquant") = i * 25.0 / 3.0;
         *entry->GetPtr<double>("d32") = sign * i / 3.0;
         writer->Fill(*entry);
         if (i == 19)
            writer->CommitCluster();
      }
   }
   file->Close();
}

/// The same three fields with each compression: none, zlib, lz4, lzma, zstd.
void Codecs(const std::string &dir)
{
   auto file = std::unique_ptr<TFile>(TFile::Open(Path(dir, "rntuple_codecs.root").c_str(), "RECREATE"));
   const std::pair<const char *, std::uint32_t> codecs[] = {{"none", 0}, {"zlib", 101}, {"lz4", 404}, {"lzma", 207}, {"zstd", 505}};
   for (const auto &[name, compression] : codecs) {
      auto model = ROOT::RNTupleModel::Create();
      auto n = model->MakeField<std::int32_t>("n");
      auto x = model->MakeField<double>("x");
      auto v = model->MakeField<std::vector<std::int16_t>>("v");
      ROOT::RNTupleWriteOptions options;
      options.SetCompression(compression);
      auto writer = ROOT::RNTupleWriter::Append(std::move(model), name, *file, options);
      for (int i = 0; i < 500; ++i) {
         *n = i * i;
         *x = i * 0.1;
         v->assign(i % 7, static_cast<std::int16_t>(i % 100));
         writer->Fill();
      }
   }
   file->Close();
}

/// Fields added while writing: b at entry 10 (a cluster boundary), c, s and p at entry 20, e at entry 25 (inside a
/// cluster); 40 entries in clusters of 10.
void Extension(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   auto a = model->MakeField<std::int32_t>("a");
   auto writer = ROOT::RNTupleWriter::Recreate(std::move(model), "extension", Path(dir, "rntuple_extension.root"), SmallPages(505));
   std::shared_ptr<float> b;
   std::shared_ptr<std::vector<std::int32_t>> c;
   std::shared_ptr<std::string> s;
   std::shared_ptr<Point> p;
   std::shared_ptr<std::array<std::int16_t, 2>> e;
   // Each updater is kept while the writer fills: in ROOT 6.38 the default entry no longer matches the model once the
   // updater that last changed it is destroyed.
   std::vector<std::unique_ptr<ROOT::RNTupleModel::RUpdater>> updaters;
   for (int i = 0; i < 40; ++i) {
      if (i == 10 || i == 20 || i == 25) {
         auto &updater = updaters.emplace_back(writer->CreateModelUpdater());
         updater->BeginUpdate();
         if (i == 10)
            b = updater->MakeField<float>("b");
         if (i == 20) {
            c = updater->MakeField<std::vector<std::int32_t>>("c");
            s = updater->MakeField<std::string>("s");
            p = updater->MakeField<Point>("p");
         }
         if (i == 25)
            e = updater->MakeField<std::array<std::int16_t, 2>>("e");
         updater->CommitUpdate();
      }
      *a = i;
      if (b)
         *b = i * 2.0f;
      if (c)
         c->assign(i % 3, i);
      if (s)
         *s = std::string(i % 3, 'x');
      if (p)
         *p = Point{float(i), i * 0.5, "p"};
      if (e)
         *e = {static_cast<std::int16_t>(i), static_cast<std::int16_t>(-i)};
      writer->Fill();
      if (i % 10 == 9)
         writer->CommitCluster();
   }
}

/// Projected fields: missing_et projects met; jet_pt (an RVec) projects jets._0.pt; njets and njets64 are the sizes
/// of jets. 12 entries in clusters of 4.
void Projected(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   auto met = model->MakeField<float>("met");
   auto jets = model->MakeField<std::vector<Jet>>("jets");
   model->AddProjectedField(std::make_unique<ROOT::RField<float>>("missing_et"), [](const std::string &) { return "met"; });
   model->AddProjectedField(std::make_unique<ROOT::RField<ROOT::RVec<float>>>("jet_pt"), [](const std::string &name) {
      return name == "jet_pt" ? std::string("jets") : std::string("jets._0.pt");
   });
   model->AddProjectedField(std::make_unique<ROOT::RField<ROOT::RNTupleCardinality<std::uint32_t>>>("njets"), [](const std::string &) { return "jets"; });
   model->AddProjectedField(std::make_unique<ROOT::RField<ROOT::RNTupleCardinality<std::uint64_t>>>("njets64"), [](const std::string &) { return "jets"; });
   auto writer = ROOT::RNTupleWriter::Recreate(std::move(model), "projected", Path(dir, "rntuple_projected.root"));
   for (int i = 0; i < 12; ++i) {
      *met = i * 1.5f;
      jets->clear();
      for (int k = 0; k < i % 4; ++k)
         jets->push_back(Jet{float(10 * i + k), -float(k)});
      writer->Fill();
      if (i % 4 == 3)
         writer->CommitCluster();
   }
}

/// Two column representations: x as Real64 or Real32, v's offsets as Index64 or SplitIndex32. Clusters of 5 entries
/// switch between them: 0, 1, 0, 1.
void Representations(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   using T = ROOT::ENTupleColumnType;
   auto x = std::make_unique<ROOT::RField<double>>("x");
   x->SetColumnRepresentatives({{T::kReal64}, {T::kReal32}});
   model->AddField(std::move(x));
   auto v = std::make_unique<ROOT::RField<std::vector<std::int32_t>>>("v");
   v->SetColumnRepresentatives({{T::kIndex64}, {T::kSplitIndex32}});
   model->AddField(std::move(v));
   auto writer = ROOT::RNTupleWriter::Recreate(std::move(model), "representations", Path(dir, "rntuple_representations.root"));
   auto entry = writer->CreateEntry();
   auto &fx = const_cast<ROOT::RFieldBase &>(writer->GetModel().GetConstField("x"));
   auto &fv = const_cast<ROOT::RFieldBase &>(writer->GetModel().GetConstField("v"));
   for (int i = 0; i < 20; ++i) {
      *entry->GetPtr<double>("x") = i * 0.75;
      entry->GetPtr<std::vector<std::int32_t>>("v")->assign(i % 3, i);
      writer->Fill(*entry);
      if (i % 5 == 4) {
         writer->CommitCluster();
         const std::uint16_t next = (i / 5 + 1) % 2;
         ROOT::Internal::RFieldRepresentationModifier::SetPrimaryColumnRepresentation(fx, next);
         ROOT::Internal::RFieldRepresentationModifier::SetPrimaryColumnRepresentation(fv, next);
      }
   }
}

/// An RNTuple without entries.
void Empty_(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   model->MakeField<std::int32_t>("a");
   model->MakeField<std::vector<float>>("v");
   model->MakeField<std::string>("s");
   ROOT::RNTupleWriter::Recreate(std::move(model), "empty", Path(dir, "rntuple_empty.root"));
}

/// A field stored by the ROOT streamer (obj) beside one that is not (n); 5 entries.
void Streamer(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   auto n = model->MakeField<std::int32_t>("n");
   model->AddField(std::make_unique<ROOT::RStreamerField>("obj", "Streamed"));
   auto writer = ROOT::RNTupleWriter::Recreate(std::move(model), "streamer", Path(dir, "rntuple_streamer.root"));
   auto entry = writer->CreateEntry();
   for (int i = 0; i < 5; ++i) {
      *entry->GetPtr<std::int32_t>("n") = i;
      auto obj = entry->GetPtr<Streamed>("obj");
      obj->a = i;
      obj->v.assign(i, i);
      writer->Fill(*entry);
   }
}

/// A maximum key size of 4096 bytes: the page of big (8000 bytes uncompressed and incompressible) spans two keys;
/// small's page does not. One entry.
void Chunked(const std::string &dir)
{
   auto model = ROOT::RNTupleModel::Create();
   auto small = model->MakeField<std::int32_t>("small");
   auto big = model->MakeField<std::vector<std::uint64_t>>("big");
   ROOT::RNTupleWriteOptions options;
   options.SetCompression(0);
   ROOT::Internal::RNTupleWriteOptionsManip::SetMaxKeySize(options, 4096);
   auto writer = ROOT::RNTupleWriter::Recreate(std::move(model), "chunked", Path(dir, "rntuple_chunked.root"), options);
   *small = 42;
   std::uint64_t state = 1;
   for (int k = 0; k < 1000; ++k) {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      big->push_back(state);
   }
   writer->Fill();
}

} // namespace

void make_rntuple_fixtures(const char *outDir)
{
   const std::string dir = outDir;
   Types(dir);
   Encodings(dir);
   Codecs(dir);
   Extension(dir);
   Projected(dir);
   Representations(dir);
   Empty_(dir);
   Streamer(dir);
   Chunked(dir);
}
