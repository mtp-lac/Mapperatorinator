using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Realms;
using Realms.Schema;

return Run(args);

static int Run(string[] args)
{
    try
    {
        if (args.Length == 0)
        {
            throw new ArgumentException("Expected a command: catalog, manifest, write-fixture, or hold-writer.");
        }

        return args[0] switch
        {
            "catalog" => RunCatalog(args[1..]),
            "manifest" => RunManifest(args[1..]),
            "write-fixture" => RunWriteFixture(args[1..]),
            "hold-writer" => RunHoldWriter(args[1..]),
            _ => throw new ArgumentException($"Unknown command '{args[0]}'.")
        };
    }
    catch (FileNotFoundException ex)
    {
        Console.Error.WriteLine($"FILE_NOT_FOUND: {ex.Message}");
        return 3;
    }
    catch (SchemaException ex)
    {
        Console.Error.WriteLine($"UNSUPPORTED_SCHEMA: {ex.Message}");
        return 4;
    }
    catch (Exception ex)
    {
        Console.Error.WriteLine($"ERROR {ex.GetType().Name}: {ex.Message}");
        return 2;
    }
}

static Dictionary<string, string?> ParseFlags(string[] args)
{
    var result = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
    for (var i = 0; i < args.Length; i++)
    {
        var token = args[i];
        if (!token.StartsWith("--", StringComparison.Ordinal))
        {
            throw new ArgumentException($"Unexpected argument: {token}");
        }
        var key = token[2..];
        if (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
        {
            result[key] = args[++i];
        }
        else
        {
            result[key] = "true";
        }
    }
    return result;
}

static string RequireFlag(Dictionary<string, string?> flags, string name)
{
    if (!flags.TryGetValue(name, out var value) || string.IsNullOrWhiteSpace(value))
    {
        throw new ArgumentException($"Missing required option --{name}.");
    }
    return value;
}

static Realm OpenReadOnlySnapshot(string databasePath)
{
    if (!File.Exists(databasePath))
    {
        throw new FileNotFoundException($"Realm snapshot does not exist: {databasePath}", databasePath);
    }

    var config = new RealmConfiguration(databasePath)
    {
        IsDynamic = true,
        IsReadOnly = true,
    };
    return Realm.GetInstance(config);
}

static Dictionary<string, ObjectSchema> IndexSchema(Realm realm)
{
    var map = new Dictionary<string, ObjectSchema>(StringComparer.Ordinal);
    foreach (var table in realm.Schema)
    {
        map[table.Name] = table;
    }
    return map;
}

static ObjectSchema RequireTable(Dictionary<string, ObjectSchema> schema, string name, params (string Name, PropertyType? ExpectedType)[] properties)
{
    if (!schema.TryGetValue(name, out var table))
    {
        throw new SchemaException($"Unsupported lazer schema: missing {name}");
    }
    foreach (var (property, expectedType) in properties)
    {
        if (!table.TryFindProperty(property, out var prop))
        {
            throw new SchemaException($"Unsupported lazer schema property: {name}.{property}");
        }
        if (expectedType is PropertyType expected)
        {
            var baseType = prop.Type & ~PropertyType.Nullable;
            if (baseType != expected)
            {
                throw new SchemaException($"Unsupported lazer schema property type: {name}.{property} ({prop.Type})");
            }
        }
    }
    return table;
}

static bool HasProp(ObjectSchema table, string name) => table.TryFindProperty(name, out _);

static RealmValue GetVal(IRealmObjectBase obj, ObjectSchema table, string name)
{
    return HasProp(table, name) ? obj.DynamicApi.Get<RealmValue>(name) : RealmValue.Null;
}

static string GetString(IRealmObjectBase obj, ObjectSchema table, string name)
{
    var value = GetVal(obj, table, name);
    return value.Type == RealmValueType.String ? value.AsString() ?? string.Empty : string.Empty;
}

static long? GetLong(IRealmObjectBase obj, ObjectSchema table, string name)
{
    var value = GetVal(obj, table, name);
    return value.Type == RealmValueType.Int ? value.AsInt64() : null;
}

static double? GetFiniteDouble(IRealmObjectBase obj, ObjectSchema table, string name)
{
    var value = GetVal(obj, table, name);
    double? parsed = value.Type switch
    {
        RealmValueType.Double => value.AsDouble(),
        RealmValueType.Float => value.AsFloat(),
        RealmValueType.Int => value.AsInt64(),
        _ => null,
    };
    return parsed is double d && double.IsFinite(d) ? d : null;
}

static bool GetBool(IRealmObjectBase obj, ObjectSchema table, string name)
{
    var value = GetVal(obj, table, name);
    return value.Type == RealmValueType.Bool && value.AsBool();
}

static Guid? GetGuid(IRealmObjectBase obj, ObjectSchema table, string name)
{
    var value = GetVal(obj, table, name);
    return value.Type == RealmValueType.Guid ? value.AsGuid() : null;
}

static IRealmObjectBase? GetLinked(IRealmObjectBase obj, ObjectSchema table, string name)
{
    if (!HasProp(table, name))
    {
        return null;
    }
    try
    {
        return obj.DynamicApi.Get<IRealmObjectBase?>(name);
    }
    catch
    {
        return null;
    }
}

static bool IsHex(string value, int expectedLength)
{
    if (value.Length != expectedLength)
    {
        return false;
    }
    foreach (var ch in value)
    {
        var ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
        if (!ok)
        {
            return false;
        }
    }
    return true;
}

static List<Dictionary<string, object?>> ReadCollections(Realm realm, Dictionary<string, ObjectSchema> schema)
{
    var collections = new List<Dictionary<string, object?>>();
    if (!schema.TryGetValue("BeatmapCollection", out var collectionTable))
    {
        return collections;
    }
    if (!HasProp(collectionTable, "Name") || !HasProp(collectionTable, "BeatmapMD5Hashes"))
    {
        throw new SchemaException("Unsupported lazer schema property: BeatmapCollection");
    }
    foreach (var collection in realm.DynamicApi.All("BeatmapCollection"))
    {
        var name = GetString(collection, collectionTable, "Name");
        var hashes = new List<string>();
        foreach (var hash in collection.DynamicApi.GetList<string>("BeatmapMD5Hashes"))
        {
            if (hash is null)
            {
                throw new SchemaException("Unsupported lazer mapping: null BeatmapMD5Hashes entry");
            }
            hashes.Add(hash);
        }
        collections.Add(new Dictionary<string, object?>
        {
            ["name"] = name,
            ["hashes"] = hashes,
        });
    }
    return collections;
}

static void WriteJsonAtomic(string outputPath, object payload)
{
    var fullPath = Path.GetFullPath(outputPath);
    Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
    var tempPath = fullPath + ".tmp";
    var options = new JsonSerializerOptions
    {
        WriteIndented = false,
    };
    var json = JsonSerializer.Serialize(payload, options);
    File.WriteAllText(tempPath, json, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
    File.Move(tempPath, fullPath, overwrite: true);
}

static int RunCatalog(string[] args)
{
    var flags = ParseFlags(args);
    var databasePath = RequireFlag(flags, "database");
    var outputPath = RequireFlag(flags, "output");

    var totalWatch = Stopwatch.StartNew();
    var openWatch = Stopwatch.StartNew();
    using var realm = OpenReadOnlySnapshot(databasePath);
    openWatch.Stop();

    var projectWatch = Stopwatch.StartNew();
    var schema = IndexSchema(realm);
    var setTable = RequireTable(schema, "BeatmapSet",
        ("ID", PropertyType.Guid), ("Files", PropertyType.Object | PropertyType.Array));
    var usageTable = RequireTable(schema, "RealmNamedFileUsage",
        ("Filename", PropertyType.String), ("File", PropertyType.Object));
    var fileTable = RequireTable(schema, "File", ("Hash", PropertyType.String));
    var beatmapTable = RequireTable(schema, "Beatmap",
        ("ID", PropertyType.Guid), ("Hash", PropertyType.String), ("MD5Hash", PropertyType.String));

    schema.TryGetValue("BeatmapMetadata", out var metadataTable);
    schema.TryGetValue("BeatmapDifficulty", out var difficultyTable);
    schema.TryGetValue("Ruleset", out var rulesetTable);
    schema.TryGetValue("RealmUser", out var userTable);

    var maps = new List<Dictionary<string, object?>>();
    var skipped = new List<Dictionary<string, string>>();
    var hasSetBeatmaps = HasProp(setTable, "Beatmaps");

    var setFileIndex = new Dictionary<Guid, Dictionary<string, string>>();
    var setOnlineIds = new Dictionary<Guid, long>();
    var deletedSetIds = new HashSet<Guid>();

    foreach (var set in realm.DynamicApi.All("BeatmapSet"))
    {
        var setGuid = GetGuid(set, setTable, "ID");
        if (setGuid is null)
        {
            skipped.Add(new Dictionary<string, string> { ["path"] = "BeatmapSet", ["reason"] = "malformed BeatmapSet ID" });
            continue;
        }
        if (GetBool(set, setTable, "DeletePending"))
        {
            deletedSetIds.Add(setGuid.Value);
            continue;
        }
        var onlineId = GetLong(set, setTable, "OnlineID");
        setOnlineIds[setGuid.Value] = onlineId is long oid && oid > 0 ? oid : -1;

        var hashToName = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var usage in set.DynamicApi.GetList<IRealmObjectBase>("Files"))
        {
            var fileObj = GetLinked(usage, usageTable, "File");
            if (fileObj is null)
            {
                continue;
            }
            var filename = GetString(usage, usageTable, "Filename");
            var hash = GetString(fileObj, fileTable, "Hash").Trim().ToLowerInvariant();
            if (string.IsNullOrEmpty(filename) || !filename.EndsWith(".osu", StringComparison.OrdinalIgnoreCase) || !IsHex(hash, 64))
            {
                continue;
            }
            if (!hashToName.TryGetValue(hash, out var existing) ||
                string.Compare(filename, existing, StringComparison.OrdinalIgnoreCase) < 0)
            {
                hashToName[hash] = filename;
            }
        }
        setFileIndex[setGuid.Value] = hashToName;

        if (hasSetBeatmaps)
        {
            var setMetadata = GetLinked(set, setTable, "Metadata");
            foreach (var beatmap in set.DynamicApi.GetList<IRealmObjectBase>("Beatmaps"))
            {
                ProjectBeatmap(
                    beatmap, setGuid.Value, setOnlineIds[setGuid.Value], hashToName, setMetadata,
                    beatmapTable, metadataTable, difficultyTable, rulesetTable, userTable,
                    maps, skipped);
            }
        }
    }

    if (!hasSetBeatmaps)
    {
        foreach (var beatmap in realm.DynamicApi.All("Beatmap"))
        {
            var owningSet = GetLinked(beatmap, beatmapTable, "BeatmapSet");
            if (owningSet is null)
            {
                skipped.Add(new Dictionary<string, string> { ["path"] = "Beatmap", ["reason"] = "missing owning BeatmapSet" });
                continue;
            }
            var setGuid = GetGuid(owningSet, setTable, "ID");
            if (setGuid is null || deletedSetIds.Contains(setGuid.Value))
            {
                continue;
            }
            setFileIndex.TryGetValue(setGuid.Value, out var hashToName);
            setOnlineIds.TryGetValue(setGuid.Value, out var setOnlineId);
            var setMetadata = GetLinked(owningSet, setTable, "Metadata");
            ProjectBeatmap(
                beatmap, setGuid.Value, setOnlineId > 0 ? setOnlineId : -1,
                hashToName ?? new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
                setMetadata, beatmapTable, metadataTable, difficultyTable, rulesetTable, userTable,
                maps, skipped);
        }
    }

    var collections = ReadCollections(realm, schema);
    projectWatch.Stop();

    var writeWatch = Stopwatch.StartNew();
    var payload = new Dictionary<string, object?>
    {
        ["protocol_version"] = 1,
        ["maps"] = maps,
        ["collections"] = collections,
        ["skipped"] = skipped,
        ["timings_ms"] = new Dictionary<string, double>
        {
            ["open"] = openWatch.Elapsed.TotalMilliseconds,
            ["project"] = projectWatch.Elapsed.TotalMilliseconds,
            ["total"] = totalWatch.Elapsed.TotalMilliseconds,
        },
    };
    WriteJsonAtomic(outputPath, payload);
    writeWatch.Stop();
    return 0;
}

static void ProjectBeatmap(
    IRealmObjectBase beatmap,
    Guid setGuid,
    long setOnlineId,
    Dictionary<string, string> hashToName,
    IRealmObjectBase? setMetadata,
    ObjectSchema beatmapTable,
    ObjectSchema? metadataTable,
    ObjectSchema? difficultyTable,
    ObjectSchema? rulesetTable,
    ObjectSchema? userTable,
    List<Dictionary<string, object?>> maps,
    List<Dictionary<string, string>> skipped)
{
    var beatmapGuid = GetGuid(beatmap, beatmapTable, "ID");
    var label = beatmapGuid?.ToString("D") ?? "Beatmap";

    if (GetBool(beatmap, beatmapTable, "Hidden"))
    {
        skipped.Add(new Dictionary<string, string> { ["path"] = label, ["reason"] = "hidden difficulty" });
        return;
    }

    int? mode = null;
    var rulesetObj = GetLinked(beatmap, beatmapTable, "Ruleset");
    if (rulesetObj is not null && rulesetTable is not null)
    {
        var rulesetId = GetLong(rulesetObj, rulesetTable, "OnlineID");
        if (rulesetId is long rid && rid >= 0 && rid <= 3)
        {
            mode = (int)rid;
        }
    }
    if (mode is null)
    {
        skipped.Add(new Dictionary<string, string> { ["path"] = label, ["reason"] = "unsupported or custom ruleset" });
        return;
    }

    var md5 = GetString(beatmap, beatmapTable, "MD5Hash").Trim().ToLowerInvariant();
    if (!IsHex(md5, 32))
    {
        skipped.Add(new Dictionary<string, string> { ["path"] = label, ["reason"] = "missing or invalid MD5Hash" });
        return;
    }

    var sha256 = GetString(beatmap, beatmapTable, "Hash").Trim().ToLowerInvariant();
    if (!IsHex(sha256, 64))
    {
        skipped.Add(new Dictionary<string, string> { ["path"] = label, ["reason"] = "missing or invalid SHA-256 Hash" });
        return;
    }

    if (!hashToName.TryGetValue(sha256, out var logicalFile) || string.IsNullOrWhiteSpace(logicalFile))
    {
        skipped.Add(new Dictionary<string, string> { ["path"] = label, ["reason"] = "beatmap file mapping not found in BeatmapSet.Files" });
        return;
    }

    long? totalObjects = null;
    if (HasProp(beatmapTable, "TotalObjectCount"))
    {
        var rawTotal = GetLong(beatmap, beatmapTable, "TotalObjectCount");
        if (rawTotal == 0)
        {
            skipped.Add(new Dictionary<string, string> { ["path"] = logicalFile, ["reason"] = "no hit objects" });
            return;
        }
        if (rawTotal is long positiveTotal && positiveTotal > 0)
        {
            totalObjects = positiveTotal;
        }
    }

    var mapOnlineId = GetLong(beatmap, beatmapTable, "OnlineID");
    var version = GetString(beatmap, beatmapTable, "DifficultyName");
    var rawBpm = GetFiniteDouble(beatmap, beatmapTable, "BPM");
    double? bpm = rawBpm is double b && b >= 0 ? b : null;
    var rawLengthMs = GetFiniteDouble(beatmap, beatmapTable, "Length");
    double? hitLengthSec = rawLengthMs is double ms && ms >= 0 ? ms / 1000.0 : null;

    double? hp = null, cs = null, od = null, ar = null;
    var diffObj = GetLinked(beatmap, beatmapTable, "Difficulty");
    if (diffObj is not null && difficultyTable is not null)
    {
        hp = GetFiniteDouble(diffObj, difficultyTable, "DrainRate");
        cs = GetFiniteDouble(diffObj, difficultyTable, "CircleSize");
        od = GetFiniteDouble(diffObj, difficultyTable, "OverallDifficulty");
        ar = GetFiniteDouble(diffObj, difficultyTable, "ApproachRate");
    }

    string title = "", titleUnicode = "", artist = "", artistUnicode = "", creator = "", source = "", tags = "", audio = "";
    long? previewTime = null;
    var metaObj = GetLinked(beatmap, beatmapTable, "Metadata") ?? setMetadata;
    if (metaObj is not null && metadataTable is not null)
    {
        title = GetString(metaObj, metadataTable, "Title");
        titleUnicode = GetString(metaObj, metadataTable, "TitleUnicode");
        artist = GetString(metaObj, metadataTable, "Artist");
        artistUnicode = GetString(metaObj, metadataTable, "ArtistUnicode");
        source = GetString(metaObj, metadataTable, "Source");
        tags = GetString(metaObj, metadataTable, "Tags");
        audio = GetString(metaObj, metadataTable, "AudioFile");
        previewTime = GetLong(metaObj, metadataTable, "PreviewTime");
        var authorObj = GetLinked(metaObj, metadataTable, "Author");
        if (authorObj is not null)
        {
            var authorSchema = userTable ?? authorObj.ObjectSchema;
            if (authorSchema is not null)
            {
                creator = GetString(authorObj, authorSchema, "Username");
            }
        }
    }

    maps.Add(new Dictionary<string, object?>
    {
        ["set_guid"] = setGuid.ToString("D"),
        ["beatmap_guid"] = beatmapGuid?.ToString("D") ?? string.Empty,
        ["set_id"] = setOnlineId,
        ["map_id"] = mapOnlineId is long mid && mid > 0 ? mid : -1,
        ["md5"] = md5,
        ["sha256"] = sha256,
        ["file"] = logicalFile,
        ["version"] = version,
        ["title"] = title,
        ["title_unicode"] = titleUnicode,
        ["artist"] = artist,
        ["artist_unicode"] = artistUnicode,
        ["creator"] = creator,
        ["source"] = source,
        ["tags"] = tags,
        ["mode"] = mode.Value,
        ["audio"] = audio,
        ["bpm"] = bpm,
        ["hp"] = hp,
        ["cs"] = cs,
        ["od"] = od,
        ["ar"] = ar,
        ["hit_length"] = hitLengthSec,
        ["preview_time"] = previewTime,
        ["total_objects"] = totalObjects,
    });
}

static int RunManifest(string[] args)
{
    var flags = ParseFlags(args);
    var databasePath = RequireFlag(flags, "database");
    var outputPath = RequireFlag(flags, "output");
    var includeCollections = flags.ContainsKey("include-collections");

    using var realm = OpenReadOnlySnapshot(databasePath);
    var schema = IndexSchema(realm);
    var setTable = RequireTable(schema, "BeatmapSet",
        ("ID", PropertyType.Guid), ("OnlineID", PropertyType.Int), ("Files", PropertyType.Object | PropertyType.Array));
    var usageTable = RequireTable(schema, "RealmNamedFileUsage",
        ("Filename", PropertyType.String), ("File", PropertyType.Object));
    var fileTable = RequireTable(schema, "File", ("Hash", PropertyType.String));

    var hasBeatmapTable = schema.TryGetValue("Beatmap", out var beatmapTable)
        && HasProp(beatmapTable, "Hash")
        && HasProp(beatmapTable, "MD5Hash");
    var hasSetBeatmaps = hasBeatmapTable && HasProp(setTable, "Beatmaps");

    var sets = new List<Dictionary<string, object?>>();
    foreach (var set in realm.DynamicApi.All("BeatmapSet"))
    {
        if (GetBool(set, setTable, "DeletePending"))
        {
            continue;
        }
        var setGuid = GetGuid(set, setTable, "ID");
        if (setGuid is null)
        {
            continue;
        }
        var files = new List<Dictionary<string, string>>();
        var hashToName = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var usage in set.DynamicApi.GetList<IRealmObjectBase>("Files"))
        {
            var filename = GetString(usage, usageTable, "Filename");
            var fileObj = GetLinked(usage, usageTable, "File");
            if (fileObj is null)
            {
                // Preserve broken entry with empty hash so the Python importer
                // isolates it per-map/per-set instead of aborting unrelated selections.
                files.Add(new Dictionary<string, string>
                {
                    ["name"] = filename,
                    ["hash"] = string.Empty,
                });
                continue;
            }
            var hash = GetString(fileObj, fileTable, "Hash");
            files.Add(new Dictionary<string, string>
            {
                ["name"] = filename,
                ["hash"] = hash,
            });
            var lowerHash = hash.Trim().ToLowerInvariant();
            if (!string.IsNullOrEmpty(filename) && filename.EndsWith(".osu", StringComparison.OrdinalIgnoreCase) && IsHex(lowerHash, 64))
            {
                if (!hashToName.TryGetValue(lowerHash, out var existing) ||
                    string.Compare(filename, existing, StringComparison.OrdinalIgnoreCase) < 0)
                {
                    hashToName[lowerHash] = filename;
                }
            }
        }
        var onlineId = GetLong(set, setTable, "OnlineID");
        var setEntry = new Dictionary<string, object?>
        {
            ["id"] = setGuid.Value.ToString("N"),
            ["online_id"] = onlineId ?? -1,
            ["files"] = files,
        };

        if (hasSetBeatmaps && beatmapTable is not null)
        {
            var beatmaps = new List<Dictionary<string, object?>>();
            foreach (var beatmap in set.DynamicApi.GetList<IRealmObjectBase>("Beatmaps"))
            {
                if (GetBool(beatmap, beatmapTable, "Hidden"))
                {
                    continue;
                }
                var md5 = GetString(beatmap, beatmapTable, "MD5Hash").Trim().ToLowerInvariant();
                var sha256 = GetString(beatmap, beatmapTable, "Hash").Trim().ToLowerInvariant();
                var beatmapGuid = GetGuid(beatmap, beatmapTable, "ID")?.ToString("D") ?? string.Empty;
                hashToName.TryGetValue(sha256, out var logicalFile);
                beatmaps.Add(new Dictionary<string, object?>
                {
                    ["id"] = beatmapGuid,
                    ["md5"] = md5,
                    ["sha256"] = sha256,
                    ["file"] = logicalFile ?? string.Empty,
                });
            }
            setEntry["beatmaps"] = beatmaps;
        }
        sets.Add(setEntry);
    }

    var payload = new Dictionary<string, object?>
    {
        ["protocol_version"] = 1,
        ["sets"] = sets,
    };
    if (includeCollections)
    {
        payload["collections"] = ReadCollections(realm, schema);
    }

    WriteJsonAtomic(outputPath, payload);
    return 0;
}

static int RunHoldWriter(string[] args)
{
    var flags = ParseFlags(args);
    var databasePath = RequireFlag(flags, "database");
    var readyPath = RequireFlag(flags, "ready");
    var releasePath = RequireFlag(flags, "release");

    if (!File.Exists(databasePath))
    {
        throw new FileNotFoundException($"Database does not exist: {databasePath}", databasePath);
    }
    var config = new RealmConfiguration(databasePath)
    {
        IsDynamic = true,
        IsReadOnly = false,
    };
    using var realm = Realm.GetInstance(config);
    File.WriteAllText(readyPath, "ready", Encoding.UTF8);
    var deadline = DateTime.UtcNow.AddSeconds(30);
    while (!File.Exists(releasePath) && DateTime.UtcNow < deadline)
    {
        Thread.Sleep(25);
    }
    return 0;
}

static int RunWriteFixture(string[] args)
{
    var flags = ParseFlags(args);
    var databasePath = RequireFlag(flags, "database");
    var inputPath = RequireFlag(flags, "input");

    if (File.Exists(databasePath))
    {
        throw new IOException($"Refusing to overwrite existing fixture database: {databasePath}");
    }
    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(databasePath))!);

    using var doc = JsonDocument.Parse(File.ReadAllText(inputPath, Encoding.UTF8));
    var root = doc.RootElement;
    var mode = root.TryGetProperty("schema", out var schemaElem) ? schemaElem.GetString() ?? "full" : "full";
    var includeCollections = !root.TryGetProperty("include_collections", out var icElem) || icElem.GetBoolean();
    var filesPropName = root.TryGetProperty("files_property_name", out var fpElem)
        ? fpElem.GetString() ?? "Files"
        : "Files";

    static Property Prim(string name, RealmValueType type, bool nullable = false) =>
        Property.Primitive(name, type, false, IndexType.None, nullable, null);

    var schemaBuilder = new RealmSchema.Builder();
    schemaBuilder.Add(BuildTable("File", Prim("Hash", RealmValueType.String)));
    schemaBuilder.Add(BuildTable("RealmNamedFileUsage",
        Prim("Filename", RealmValueType.String),
        Property.Object("File", "File")));

    if (mode == "full")
    {
        schemaBuilder.Add(BuildTable("RealmUser",
            Prim("Username", RealmValueType.String),
            Prim("OnlineID", RealmValueType.Int, nullable: true)));
        schemaBuilder.Add(BuildTable("Ruleset",
            Prim("ShortName", RealmValueType.String),
            Prim("OnlineID", RealmValueType.Int)));
        schemaBuilder.Add(BuildTable("BeatmapDifficulty",
            Prim("DrainRate", RealmValueType.Float),
            Prim("CircleSize", RealmValueType.Float),
            Prim("OverallDifficulty", RealmValueType.Float),
            Prim("ApproachRate", RealmValueType.Float)));
        schemaBuilder.Add(BuildTable("BeatmapMetadata",
            Prim("Title", RealmValueType.String),
            Prim("TitleUnicode", RealmValueType.String),
            Prim("Artist", RealmValueType.String),
            Prim("ArtistUnicode", RealmValueType.String),
            Prim("Source", RealmValueType.String),
            Prim("Tags", RealmValueType.String),
            Prim("AudioFile", RealmValueType.String),
            Prim("PreviewTime", RealmValueType.Int),
            Property.Object("Author", "RealmUser")));
        schemaBuilder.Add(BuildTable("Beatmap",
            Prim("ID", RealmValueType.Guid),
            Prim("OnlineID", RealmValueType.Int, nullable: true),
            Prim("DifficultyName", RealmValueType.String),
            Prim("Hash", RealmValueType.String),
            Prim("MD5Hash", RealmValueType.String),
            Prim("Length", RealmValueType.Double),
            Prim("BPM", RealmValueType.Double),
            Prim("Hidden", RealmValueType.Bool),
            Prim("TotalObjectCount", RealmValueType.Int),
            Property.Object("Ruleset", "Ruleset"),
            Property.Object("Difficulty", "BeatmapDifficulty"),
            Property.Object("Metadata", "BeatmapMetadata")));
        schemaBuilder.Add(BuildTable("BeatmapSet",
            Prim("ID", RealmValueType.Guid),
            Prim("OnlineID", RealmValueType.Int, nullable: true),
            Prim("DeletePending", RealmValueType.Bool),
            Property.ObjectList(filesPropName, "RealmNamedFileUsage"),
            Property.ObjectList("Beatmaps", "Beatmap")));
    }
    else
    {
        schemaBuilder.Add(BuildTable("BeatmapSet",
            Prim("ID", RealmValueType.Guid),
            Prim("OnlineID", RealmValueType.Int, nullable: true),
            Prim("DeletePending", RealmValueType.Bool),
            Property.ObjectList(filesPropName, "RealmNamedFileUsage")));
    }

    if (includeCollections)
    {
        schemaBuilder.Add(BuildTable("BeatmapCollection",
            Prim("ID", RealmValueType.Guid),
            Prim("Name", RealmValueType.String),
            Property.PrimitiveList("BeatmapMD5Hashes", RealmValueType.String)));
    }

    var config = new RealmConfiguration(databasePath)
    {
        IsDynamic = true,
        Schema = schemaBuilder.Build(),
    };
    using var realm = Realm.GetInstance(config);
    using var tx = realm.BeginWrite();

    if (root.TryGetProperty("sets", out var setsElem))
    {
        foreach (var setJson in setsElem.EnumerateArray())
        {
            var setObj = realm.DynamicApi.CreateObject("BeatmapSet");
            setObj.DynamicApi.Set("ID", (RealmValue)Guid.Parse(setJson.GetProperty("id").GetString()!));
            if (setJson.TryGetProperty("online_id", out var oidElem) && oidElem.ValueKind == JsonValueKind.Number)
            {
                setObj.DynamicApi.Set("OnlineID", (RealmValue)oidElem.GetInt64());
            }
            else
            {
                setObj.DynamicApi.Set("OnlineID", RealmValue.Null);
            }
            var delPending = setJson.TryGetProperty("delete_pending", out var dpElem) && dpElem.GetBoolean();
            setObj.DynamicApi.Set("DeletePending", (RealmValue)delPending);

            if (setJson.TryGetProperty("files", out var filesElem))
            {
                var fileList = setObj.DynamicApi.GetList<IRealmObjectBase>(filesPropName);
                foreach (var fileJson in filesElem.EnumerateArray())
                {
                    var fileObj = realm.DynamicApi.CreateObject("File");
                    fileObj.DynamicApi.Set("Hash", (RealmValue)(fileJson.GetProperty("hash").GetString() ?? ""));
                    var usage = realm.DynamicApi.CreateObject("RealmNamedFileUsage");
                    usage.DynamicApi.Set("Filename", (RealmValue)(fileJson.GetProperty("name").GetString() ?? ""));
                    usage.DynamicApi.Set("File", RealmValue.Object(fileObj));
                    fileList.Add(usage);
                }
            }

            if (mode == "full" && setJson.TryGetProperty("beatmaps", out var beatmapsElem))
            {
                var bmList = setObj.DynamicApi.GetList<IRealmObjectBase>("Beatmaps");
                foreach (var bmJson in beatmapsElem.EnumerateArray())
                {
                    var bm = realm.DynamicApi.CreateObject("Beatmap");
                    bm.DynamicApi.Set("ID", (RealmValue)Guid.Parse(bmJson.GetProperty("id").GetString()!));
                    if (bmJson.TryGetProperty("online_id", out var boid) && boid.ValueKind == JsonValueKind.Number)
                    {
                        bm.DynamicApi.Set("OnlineID", (RealmValue)boid.GetInt64());
                    }
                    else
                    {
                        bm.DynamicApi.Set("OnlineID", RealmValue.Null);
                    }
                    bm.DynamicApi.Set("DifficultyName", (RealmValue)GetJsonStr(bmJson, "version"));
                    bm.DynamicApi.Set("Hash", (RealmValue)GetJsonStr(bmJson, "sha256"));
                    bm.DynamicApi.Set("MD5Hash", (RealmValue)GetJsonStr(bmJson, "md5"));
                    bm.DynamicApi.Set("Length", (RealmValue)GetJsonDouble(bmJson, "length_ms", 60000.0));
                    bm.DynamicApi.Set("BPM", (RealmValue)GetJsonDouble(bmJson, "bpm", 180.0));
                    bm.DynamicApi.Set("Hidden", (RealmValue)(bmJson.TryGetProperty("hidden", out var h) && h.GetBoolean()));
                    bm.DynamicApi.Set("TotalObjectCount", (RealmValue)GetJsonLong(bmJson, "total_objects", -1));

                    var rulesetId = GetJsonLong(bmJson, "mode", 0);
                    var ruleset = realm.DynamicApi.CreateObject("Ruleset");
                    ruleset.DynamicApi.Set("OnlineID", (RealmValue)rulesetId);
                    ruleset.DynamicApi.Set("ShortName", (RealmValue)GetJsonStr(bmJson, "ruleset_short_name", "osu"));
                    bm.DynamicApi.Set("Ruleset", RealmValue.Object(ruleset));

                    var diff = realm.DynamicApi.CreateObject("BeatmapDifficulty");
                    diff.DynamicApi.Set("DrainRate", (RealmValue)(float)GetJsonDouble(bmJson, "hp", 5.0));
                    diff.DynamicApi.Set("CircleSize", (RealmValue)(float)GetJsonDouble(bmJson, "cs", 4.0));
                    diff.DynamicApi.Set("OverallDifficulty", (RealmValue)(float)GetJsonDouble(bmJson, "od", 8.0));
                    diff.DynamicApi.Set("ApproachRate", (RealmValue)(float)GetJsonDouble(bmJson, "ar", 9.0));
                    bm.DynamicApi.Set("Difficulty", RealmValue.Object(diff));

                    var author = realm.DynamicApi.CreateObject("RealmUser");
                    author.DynamicApi.Set("Username", (RealmValue)GetJsonStr(bmJson, "creator", "Mapper"));
                    author.DynamicApi.Set("OnlineID", RealmValue.Null);

                    var meta = realm.DynamicApi.CreateObject("BeatmapMetadata");
                    meta.DynamicApi.Set("Title", (RealmValue)GetJsonStr(bmJson, "title", "Song"));
                    meta.DynamicApi.Set("TitleUnicode", (RealmValue)GetJsonStr(bmJson, "title_unicode", ""));
                    meta.DynamicApi.Set("Artist", (RealmValue)GetJsonStr(bmJson, "artist", "Artist"));
                    meta.DynamicApi.Set("ArtistUnicode", (RealmValue)GetJsonStr(bmJson, "artist_unicode", ""));
                    meta.DynamicApi.Set("Source", (RealmValue)GetJsonStr(bmJson, "source", ""));
                    meta.DynamicApi.Set("Tags", (RealmValue)GetJsonStr(bmJson, "tags", ""));
                    meta.DynamicApi.Set("AudioFile", (RealmValue)GetJsonStr(bmJson, "audio", "audio.mp3"));
                    meta.DynamicApi.Set("PreviewTime", (RealmValue)GetJsonLong(bmJson, "preview_time", -1));
                    meta.DynamicApi.Set("Author", RealmValue.Object(author));
                    bm.DynamicApi.Set("Metadata", RealmValue.Object(meta));

                    bmList.Add(bm);
                }
            }
        }
    }

    if (includeCollections && root.TryGetProperty("collections", out var colsElem))
    {
        foreach (var colJson in colsElem.EnumerateArray())
        {
            var col = realm.DynamicApi.CreateObject("BeatmapCollection");
            col.DynamicApi.Set("ID", (RealmValue)Guid.Parse(colJson.GetProperty("id").GetString()!));
            col.DynamicApi.Set("Name", (RealmValue)(colJson.GetProperty("name").GetString() ?? ""));
            var list = col.DynamicApi.GetList<string>("BeatmapMD5Hashes");
            foreach (var h in colJson.GetProperty("hashes").EnumerateArray())
            {
                list.Add(h.GetString() ?? "");
            }
        }
    }

    tx.Commit();
    return 0;
}

static ObjectSchema BuildTable(string name, params Property[] properties)
{
    var builder = new ObjectSchema.Builder(name, ObjectSchema.ObjectType.RealmObject);
    foreach (var prop in properties)
    {
        builder.Add(prop);
    }
    return builder.Build();
}

static string GetJsonStr(JsonElement elem, string name, string fallback = "") =>
    elem.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? fallback : fallback;

static long GetJsonLong(JsonElement elem, string name, long fallback) =>
    elem.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt64() : fallback;

static double GetJsonDouble(JsonElement elem, string name, double fallback)
{
    if (!elem.TryGetProperty(name, out var v))
    {
        return fallback;
    }
    if (v.ValueKind == JsonValueKind.Number)
    {
        return v.GetDouble();
    }
    if (v.ValueKind == JsonValueKind.String)
    {
        var s = v.GetString();
        if (string.Equals(s, "NaN", StringComparison.OrdinalIgnoreCase)) return double.NaN;
        if (string.Equals(s, "Infinity", StringComparison.OrdinalIgnoreCase)) return double.PositiveInfinity;
        if (string.Equals(s, "-Infinity", StringComparison.OrdinalIgnoreCase)) return double.NegativeInfinity;
    }
    return fallback;
}

sealed class SchemaException : Exception
{
    public SchemaException(string message) : base(message) { }
}
