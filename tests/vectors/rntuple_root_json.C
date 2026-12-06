// Prints every RNTuple of a ROOT file as ROOT's RNTupleReader reads it, in the JSON of hep-root's rntuple_json
// example (one line per RNTuple; the values of each top-level field over entries first..last, records as objects
// with base classes as ":_0" members, optionals as the value or null, variants as the alternative held, numbers in
// full precision, non-finite ones as "nan", "inf", "-inf"). compare_rntuple.py runs it beside rntuple_json.
//
//   root -l -b -q 'rntuple_root_json.C("<file.root>", <first>, <last>, "<output.jsonl>"[, "<RNTuple>", <emulate>])'
//
// A class without a dictionary is read through ROOT's emulation of unknown types (unless emulate is false: ROOT 6.38
// aborts on some of them); a field ROOT cannot read is printed under "errors" with ROOT's message. Only the RNTuple
// named only is printed, when it is given.
// Classes of the fixtures need the dictionaries of make_rntuple_fixtures.C: load its ACLiC library first.

#include <ROOT/RField.hxx>
#include <ROOT/RNTuple.hxx>
#include <ROOT/RNTupleReader.hxx>
#include <ROOT/RNTupleTypes.hxx>
#include <TBufferJSON.h>
#include <TClass.h>
#include <TFile.h>
#include <TInterpreter.h>
#include <TKey.h>
#include <TString.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

namespace {

void Number(std::ostream &os, double v)
{
   if (std::isnan(v)) {
      os << "\"nan\"";
   } else if (std::isinf(v)) {
      os << (v > 0 ? "\"inf\"" : "\"-inf\"");
   } else {
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%.17g", v);
      os << buf;
   }
}

void String(std::ostream &os, const std::string &s)
{
   os << '"';
   for (unsigned char c : s) {
      if (c == '"' || c == '\\') {
         os << '\\' << c;
      } else if (c < 0x20) {
         char buf[8];
         std::snprintf(buf, sizeof(buf), "\\u%04x", c);
         os << buf;
      } else {
         os << c;
      }
   }
   os << '"';
}

bool StartsWith(const std::string &s, const char *prefix)
{
   return s.rfind(prefix, 0) == 0;
}

void Value(std::ostream &os, const ROOT::RFieldBase::RValue &value);

template <typename T>
const T &Ref(const ROOT::RFieldBase::RValue &value)
{
   return *static_cast<const T *>(value.GetPtr<void>().get());
}

/// Numbers, strings, sizes and bitsets by their type; everything else through its subvalues.
bool Leaf(std::ostream &os, const std::string &type, const ROOT::RFieldBase::RValue &v)
{
   if (type == "bool") os << (Ref<bool>(v) ? "true" : "false");
   else if (type == "char") os << int(Ref<signed char>(v));
   else if (type == "std::int8_t") os << int(Ref<std::int8_t>(v));
   else if (type == "std::uint8_t") os << int(Ref<std::uint8_t>(v));
   else if (type == "std::byte") os << int(Ref<std::uint8_t>(v));
   else if (type == "std::int16_t") os << Ref<std::int16_t>(v);
   else if (type == "std::uint16_t") os << Ref<std::uint16_t>(v);
   else if (type == "std::int32_t") os << Ref<std::int32_t>(v);
   else if (type == "std::uint32_t") os << Ref<std::uint32_t>(v);
   else if (type == "std::int64_t") os << Ref<std::int64_t>(v);
   else if (type == "std::uint64_t") os << Ref<std::uint64_t>(v);
   else if (type == "float") Number(os, Ref<float>(v));
   else if (type == "double") Number(os, Ref<double>(v));
   else if (type == "std::string") String(os, Ref<std::string>(v));
   else if (type == "ROOT::RNTupleCardinality<std::uint32_t>") os << std::uint32_t(Ref<ROOT::RNTupleCardinality<std::uint32_t>>(v));
   else if (type == "ROOT::RNTupleCardinality<std::uint64_t>") os << std::uint64_t(Ref<ROOT::RNTupleCardinality<std::uint64_t>>(v));
   else if (StartsWith(type, "std::bitset<")) {
      // std::bitset<N> holds its bits in unsigned long words, the first bit in the lowest of the first.
      const std::size_t n = std::stoul(type.substr(12));
      const auto *words = static_cast<const unsigned long *>(v.GetPtr<void>().get());
      os << '[';
      for (std::size_t k = 0; k < n; ++k)
         os << (k ? "," : "") << (((words[k / (8 * sizeof(unsigned long))] >> (k % (8 * sizeof(unsigned long)))) & 1) ? "true" : "false");
      os << ']';
   } else return false;
   return true;
}

void Value(std::ostream &os, const ROOT::RFieldBase::RValue &value)
{
   const auto &field = value.GetField();
   const std::string type = field.GetTypeName();
   if (Leaf(os, type, value))
      return;
   const auto parts = field.SplitValue(value);
   const auto structure = field.GetStructure();
   const bool optional = StartsWith(type, "std::optional<") || StartsWith(type, "std::unique_ptr<");
   if (structure == ROOT::ENTupleStructure::kVariant) {
      // ROOT does not split variants: the interpreter asks the std::variant which alternative it holds.
      const void *p = value.GetPtr<void>().get();
      const auto index = gInterpreter->ProcessLine(Form("((const %s *)%p)->index();", type.c_str(), p));
      if (index < 0 || std::size_t(index) >= field.GetConstSubfields().size()) {
         os << "null";
         return;
      }
      auto alternative = gInterpreter->ProcessLine(Form("(long)(const void *)&std::get<%ld>(*(const %s *)%p);", index, type.c_str(), p));
      auto &sub = const_cast<ROOT::RFieldBase &>(*field.GetConstSubfields()[index]);
      Value(os, sub.BindValue(std::shared_ptr<void>(reinterpret_cast<void *>(alternative), [](void *) {})));
   } else if (optional) {
      if (parts.empty())
         os << "null";
      else
         Value(os, parts[0]);
   } else if (structure == ROOT::ENTupleStructure::kRecord) {
      os << '{';
      const auto subfields = field.GetConstSubfields();
      for (std::size_t k = 0; k < parts.size(); ++k) {
         os << (k ? "," : "");
         String(os, subfields[k]->GetFieldName());
         os << ':';
         Value(os, parts[k]);
      }
      os << '}';
   } else if (structure == ROOT::ENTupleStructure::kCollection || field.GetNRepetitions() > 0) {
      os << '[';
      for (std::size_t k = 0; k < parts.size(); ++k) {
         os << (k ? "," : "");
         Value(os, parts[k]);
      }
      os << ']';
   } else if (structure == ROOT::ENTupleStructure::kStreamer) {
      TClass *cl = TClass::GetClass(type.c_str());
      if (!cl)
         throw std::runtime_error("no TClass for streamer type " + type);
      os << TBufferJSON::ConvertToJSON(value.GetPtr<void>().get(), cl, TBufferJSON::kNoSpaces);
   } else if (parts.size() == 1) {
      // An enum or std::atomic: its one subfield.
      Value(os, parts[0]);
   } else {
      throw std::runtime_error("no JSON for type " + type);
   }
}

} // namespace

void rntuple_root_json(const char *path, unsigned long long first, unsigned long long last, const char *output,
                       const char *only = "", bool emulate = true)
{
   std::ofstream out(output);
   auto file = std::unique_ptr<TFile>(TFile::Open(path));
   for (auto *key : TRangeDynCast<TKey>(file->GetListOfKeys())) {
      if (std::string(key->GetClassName()) != "ROOT::RNTuple" || (*only && std::string(key->GetName()) != only))
         continue;
      auto reader = ROOT::RNTupleReader::Open(key->GetName(), path);
      const auto entries = reader->GetNEntries();
      const auto stop = std::min<unsigned long long>(last, entries);
      std::map<std::string, std::string> values, errors;
      const auto &desc = reader->GetDescriptor();
      for (const auto &fd : desc.GetTopLevelFields()) {
         std::ostringstream os;
         try {
            auto view = reader->GetView<void>(fd.GetFieldName());
            os << '[';
            for (auto i = first; i < stop; ++i) {
               view(i);
               os << (i > first ? "," : "");
               Value(os, view.GetValue());
            }
            os << ']';
            values[fd.GetFieldName()] = os.str();
         } catch (const std::exception &e) {
            errors[fd.GetFieldName()] = e.what();
         }
      }
      if (emulate && !errors.empty()) {
         // Classes without a dictionary: read again with ROOT's emulation of unknown types as records, from a model
         // of every field (which fails as a whole if one field cannot be emulated).
         try {
            ROOT::RNTupleDescriptor::RCreateModelOptions options;
            options.SetEmulateUnknownTypes(true);
            auto emulated = ROOT::RNTupleReader::Open(options, key->GetName(), path);
            auto entry = emulated->CreateEntry();
            std::map<std::string, std::ostringstream> streams;
            for (auto i = first; i < stop; ++i) {
               emulated->LoadEntry(i, *entry);
               for (const auto &value : *entry) {
                  const auto name = value.GetField().GetFieldName();
                  if (!errors.count(name))
                     continue;
                  auto &os = streams[name];
                  os << (i > first ? "," : "[");
                  Value(os, value);
               }
            }
            for (auto &[name, os] : streams) {
               values[name] = os.str() + "]";
               errors.erase(name);
            }
            if (first >= stop) {
               for (auto it = errors.begin(); it != errors.end();) {
                  values[it->first] = "[]";
                  it = errors.erase(it);
               }
            }
         } catch (const std::exception &e) {
            for (auto &[name, message] : errors)
               message += std::string("; emulated: ") + e.what();
         }
      }
      out << "{\"name\":";
      String(out, key->GetName());
      out << ",\"entries\":" << entries << ",\"values\":{";
      bool firstItem = true;
      for (const auto &[name, json] : values) {
         out << (firstItem ? "" : ",");
         firstItem = false;
         String(out, name);
         out << ':' << json;
      }
      out << "},\"errors\":{";
      firstItem = true;
      for (const auto &[name, message] : errors) {
         out << (firstItem ? "" : ",");
         firstItem = false;
         String(out, name);
         out << ':';
         String(out, message);
      }
      out << "}}\n";
   }
}
