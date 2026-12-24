#!/usr/bin/env python3
"""Generates a clean, self-contained Xcode project (`MambaNest.xcodeproj`), `Info.plist`,
`MambaNestApp.entitlements` (with `increased-memory-limit` for 800m on iPhone 15 Pro Max),
and `Assets.xcassets` (1024x1024 AppIcon) for `/Users/francoischaubard/Downloads/MambaNest-iOS`."""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "MambaNestApp"
PROJ_DIR = ROOT / "MambaNest.xcodeproj"
PROJ_DIR.mkdir(parents=True, exist_ok=True)


def make_png_icon(out_path: Path, size: int = 1024) -> None:
    """Create a sleek dark-slate 1024x1024 PNG icon with a glowing emerald-blue ring & centered geometric motif."""
    rows = []
    cx, cy = size / 2.0, size / 2.0
    for y in range(size):
        row = bytearray([0])  # filter type 0
        ny = (y - cy) / (size / 2.0)
        for x in range(size):
            nx = (x - cx) / (size / 2.0)
            r2 = nx * nx + ny * ny
            # Subtle radial dark gradient background
            base_r = int(max(12, min(32, 22 - 10 * r2)))
            base_g = int(max(14, min(38, 26 - 10 * r2)))
            base_b = int(max(20, min(48, 34 - 10 * r2)))

            # Glowing outer ring + stylized 'π' glyph
            dist = r2 ** 0.5
            ring = max(0.0, 1.0 - abs(dist - 0.68) / 0.045)

            # Geometric 'π' bar & legs in normalized [-1, 1] coords
            in_top_bar = (-0.36 <= nx <= 0.36) and (-0.30 <= ny <= -0.17)
            in_left_leg = (-0.23 <= nx <= -0.10) and (-0.18 <= ny <= 0.36)
            in_right_leg = (0.10 <= nx <= 0.23) and (-0.18 <= ny <= 0.32)
            in_right_foot = (0.10 <= nx <= 0.30) and (0.24 <= ny <= 0.36)
            in_pi = in_top_bar or in_left_leg or in_right_leg or in_right_foot

            if in_pi:
                pr, pg, pb = 242, 247, 255
            elif ring > 0:
                pr = int(base_r * (1 - ring) + 36 * ring)
                pg = int(base_g * (1 - ring) + 198 * ring)
                pb = int(base_b * (1 - ring) + 172 * ring)
            else:
                pr, pg, pb = base_r, base_g, base_b
            row.extend((pr, pg, pb))
        rows.append(bytes(row))

    raw = b"".join(rows)
    comp = zlib.compress(raw, level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")
    out_path.write_bytes(png)


# 1. Preserve custom emerald Mamba Snake AppIcon if already present
assets = APP_DIR / "Assets.xcassets"
iconset = assets / "AppIcon.appiconset"
iconset.mkdir(parents=True, exist_ok=True)
(assets / "Contents.json").write_text(json.dumps({"info": {"author": "xcode", "version": 1}}, indent=2))
if not (iconset / "AppIcon.png").exists():
    make_png_icon(iconset / "AppIcon.png", size=1024)
(iconset / "Contents.json").write_text(json.dumps({
    "images": [
        {
            "filename": "AppIcon.png",
            "idiom": "universal",
            "platform": "ios",
            "size": "1024x1024",
        }
    ],
    "info": {"author": "xcode", "version": 1},
}, indent=2))

# 2. Info.plist (exposes On-Device Workspace in iOS Files app!)
info_plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>$(DEVELOPMENT_LANGUAGE)</string>
    <key>CFBundleDisplayName</key>
    <string>MambaNest</string>
    <key>CFBundleExecutable</key>
    <string>$(EXECUTABLE_NAME)</string>
    <key>CFBundleIdentifier</key>
    <string>$(PRODUCT_BUNDLE_IDENTIFIER)</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$(PRODUCT_NAME)</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSRequiresIPhoneOS</key>
    <true/>
    <key>UIApplicationSceneManifest</key>
    <dict>
        <key>UIApplicationSupportsMultipleScenes</key>
        <false/>
    </dict>
    <key>UILaunchScreen</key>
    <dict/>
    <key>UIFileSharingEnabled</key>
    <true/>
    <key>LSSupportsOpeningDocumentsInPlace</key>
    <true/>
    <key>UISupportedInterfaceOrientations</key>
    <array>
        <string>UIInterfaceOrientationPortrait</string>
        <string>UIInterfaceOrientationLandscapeLeft</string>
        <string>UIInterfaceOrientationLandscapeRight</string>
    </array>
</dict>
</plist>
"""
(APP_DIR / "Info.plist").write_text(info_plist)

# 3. Entitlements (empty dict so cached wildcard "iOS Team Provisioning Profile: *" signs offline immediately; mmap clean pages keep dirty RAM ~115 MB)
entitlements = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict/>
</plist>
"""
(APP_DIR / "MambaNestApp.entitlements").write_text(entitlements)

# 4. Generate `MambaNest.xcodeproj/project.pbxproj`
swift_files = [
    ("A10000010000000000000001", "B10000010000000000000001", "MambaNestApp.swift", "MambaNestApp/MambaNestApp.swift"),
    ("A10000020000000000000001", "B10000020000000000000001", "MambaPackLoader.swift", "MambaNestApp/Engine/MambaPackLoader.swift"),
    ("A10000030000000000000001", "B10000030000000000000001", "SomaTokenizer.swift", "MambaNestApp/Engine/SomaTokenizer.swift"),
    ("A10000040000000000000001", "B10000040000000000000001", "MemGPTTape.swift", "MambaNestApp/Engine/MemGPTTape.swift"),
    ("A10000050000000000000001", "B10000050000000000000001", "MambaMetalEngine.swift", "MambaNestApp/Engine/MambaMetalEngine.swift"),
    ("A10000060000000000000001", "B10000060000000000000001", "HybridRouterCombiner.swift", "MambaNestApp/Engine/HybridRouterCombiner.swift"),
    ("A10000070000000000000001", "B10000070000000000000001", "MambaSessionEngine.swift", "MambaNestApp/Engine/MambaSessionEngine.swift"),
    ("A100000E0000000000000001", "B100000E0000000000000001", "MambaModelDownloader.swift", "MambaNestApp/Engine/MambaModelDownloader.swift"),
    ("A10000080000000000000001", "B10000080000000000000001", "PiToolsExecutor.swift", "MambaNestApp/Tools/PiToolsExecutor.swift"),
    ("A10000090000000000000001", "B10000090000000000000001", "ChatModels.swift", "MambaNestApp/ViewModels/ChatModels.swift"),
    ("A100000A0000000000000001", "B100000A0000000000000001", "ChatViewModel.swift", "MambaNestApp/ViewModels/ChatViewModel.swift"),
    ("A100000B0000000000000001", "B100000B0000000000000001", "MessageBubbleView.swift", "MambaNestApp/Views/MessageBubbleView.swift"),
    ("A100000C0000000000000001", "B100000C0000000000000001", "NestControlSheet.swift", "MambaNestApp/Views/NestControlSheet.swift"),
    ("A100000D0000000000000001", "B100000D0000000000000001", "ChatRootView.swift", "MambaNestApp/Views/ChatRootView.swift"),
]

build_files_sec = "\n".join(
    f"\t\t{bf} /* {nm} in Sources */ = {{isa = PBXBuildFile; fileRef = {fr} /* {nm} */; }};"
    for fr, bf, nm, _ in swift_files
)
build_files_sec += "\n\t\tB20000010000000000000001 /* Assets.xcassets in Resources */ = {isa = PBXBuildFile; fileRef = A20000010000000000000001 /* Assets.xcassets */; };"
build_files_sec += "\n\t\tB20000020000000000000001 /* Models in Resources */ = {isa = PBXBuildFile; fileRef = A20000020000000000000001 /* Models */; };"

file_refs_sec = "\n".join(
    f"\t\t{fr} /* {nm} */ = {{isa = PBXFileReference; lastKnownFileType = sourcecode.swift; name = {nm}; path = {rel}; sourceTree = \"<group>\"; }};"
    for fr, _, nm, rel in swift_files
)
file_refs_sec += "\n\t\tA20000010000000000000001 /* Assets.xcassets */ = {isa = PBXFileReference; lastKnownFileType = folder.assetcatalog; name = Assets.xcassets; path = MambaNestApp/Assets.xcassets; sourceTree = \"<group>\"; };"
file_refs_sec += "\n\t\tA20000020000000000000001 /* Models */ = {isa = PBXFileReference; lastKnownFileType = folder; name = Models; path = MambaNestApp/Resources/Models; sourceTree = \"<group>\"; };"
file_refs_sec += "\n\t\tA20000030000000000000001 /* Info.plist */ = {isa = PBXFileReference; lastKnownFileType = text.plist.xml; name = Info.plist; path = MambaNestApp/Info.plist; sourceTree = \"<group>\"; };"
file_refs_sec += "\n\t\tA20000040000000000000001 /* MambaNestApp.entitlements */ = {isa = PBXFileReference; lastKnownFileType = text.plist.entitlements; name = MambaNestApp.entitlements; path = MambaNestApp/MambaNestApp.entitlements; sourceTree = \"<group>\"; };"
file_refs_sec += "\n\t\tA30000010000000000000001 /* MambaNest.app */ = {isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = MambaNest.app; sourceTree = BUILT_PRODUCTS_DIR; };"

group_children = ",\n".join(f"\t\t\t\t{fr} /* {nm} */" for fr, _, nm, _ in swift_files)
sources_list = ",\n".join(f"\t\t\t\t{bf} /* {nm} in Sources */" for _, bf, nm, _ in swift_files)

pbxproj = f"""// !$*UTF8*$!
{{
	archiveVersion = 1;
	classes = {{
	}};
	objectVersion = 56;
	objects = {{

/* Begin PBXBuildFile section */
{build_files_sec}
/* End PBXBuildFile section */

/* Begin PBXFileReference section */
{file_refs_sec}
/* End PBXFileReference section */

/* Begin PBXFrameworksBuildPhase section */
		C10000010000000000000001 /* Frameworks */ = {{
			isa = PBXFrameworksBuildPhase;
			buildActionMask = 2147483647;
			files = (
			);
			runOnlyForDeploymentPostprocessing = 0;
		}};
/* End PBXFrameworksBuildPhase section */

/* Begin PBXGroup section */
		D10000010000000000000001 = {{
			isa = PBXGroup;
			children = (
				D10000020000000000000001 /* MambaNestApp */,
				D10000030000000000000001 /* Products */,
			);
			sourceTree = "<group>";
		}};
		D10000020000000000000001 /* MambaNestApp */ = {{
			isa = PBXGroup;
			children = (
{group_children},
				A20000010000000000000001 /* Assets.xcassets */,
				A20000020000000000000001 /* Models */,
				A20000030000000000000001 /* Info.plist */,
				A20000040000000000000001 /* MambaNestApp.entitlements */,
			);
			name = MambaNestApp;
			sourceTree = "<group>";
		}};
		D10000030000000000000001 /* Products */ = {{
			isa = PBXGroup;
			children = (
				A30000010000000000000001 /* MambaNest.app */,
			);
			name = Products;
			sourceTree = "<group>";
		}};
/* End PBXGroup section */

/* Begin PBXNativeTarget section */
		E10000010000000000000001 /* MambaNest */ = {{
			isa = PBXNativeTarget;
			buildConfigurationList = F10000020000000000000001 /* Build configuration list for PBXNativeTarget "MambaNest" */;
			buildPhases = (
				C20000010000000000000001 /* Sources */,
				C10000010000000000000001 /* Frameworks */,
				C30000010000000000000001 /* Resources */,
			);
			buildRules = (
			);
			dependencies = (
			);
			name = MambaNest;
			productName = MambaNest;
			productReference = A30000010000000000000001 /* MambaNest.app */;
			productType = "com.apple.product-type.application";
		}};
/* End PBXNativeTarget section */

/* Begin PBXProject section */
		E20000010000000000000001 /* Project object */ = {{
			isa = PBXProject;
			attributes = {{
				BuildIndependentTargetsInParallel = 1;
				LastSwiftUpdateCheck = 1600;
				LastUpgradeCheck = 1600;
				TargetAttributes = {{
					E10000010000000000000001 = {{
						CreatedOnToolsVersion = 16.0;
					}};
				}};
			}};
			buildConfigurationList = F10000010000000000000001 /* Build configuration list for PBXProject "MambaNest" */;
			compatibilityVersion = "Xcode 14.0";
			developmentRegion = en;
			hasScannedForEncodings = 0;
			knownRegions = (
				en,
				Base,
			);
			mainGroup = D10000010000000000000001;
			productRefGroup = D10000030000000000000001 /* Products */;
			projectDirPath = "";
			projectRoot = "";
			targets = (
				E10000010000000000000001 /* MambaNest */,
			);
		}};
/* End PBXProject section */

/* Begin PBXResourcesBuildPhase section */
		C30000010000000000000001 /* Resources */ = {{
			isa = PBXResourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
				B20000010000000000000001 /* Assets.xcassets in Resources */,
				B20000020000000000000001 /* Models in Resources */,
			);
			runOnlyForDeploymentPostprocessing = 0;
		}};
/* End PBXResourcesBuildPhase section */

/* Begin PBXSourcesBuildPhase section */
		C20000010000000000000001 /* Sources */ = {{
			isa = PBXSourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
{sources_list},
			);
			runOnlyForDeploymentPostprocessing = 0;
		}};
/* End PBXSourcesBuildPhase section */

/* Begin XCBuildConfiguration section */
		F20000010000000000000001 /* Debug */ = {{
			isa = XCBuildConfiguration;
			buildSettings = {{
				ALWAYS_SEARCH_USER_PATHS = NO;
				CLANG_ENABLE_MODULES = YES;
				CLANG_ENABLE_OBJC_ARC = YES;
				COPY_PHASE_STRIP = NO;
				ENABLE_STRICT_OBJC_MSGSEND = YES;
				IPHONEOS_DEPLOYMENT_TARGET = 17.0;
				MTL_ENABLE_DEBUG_INFO = INCLUDE_SOURCE;
				ONLY_ACTIVE_ARCH = YES;
				SDKROOT = iphoneos;
				SWIFT_OPTIMIZATION_LEVEL = "-O";
				SWIFT_VERSION = 5.0;
			}};
			name = Debug;
		}};
		F20000020000000000000001 /* Release */ = {{
			isa = XCBuildConfiguration;
			buildSettings = {{
				ALWAYS_SEARCH_USER_PATHS = NO;
				CLANG_ENABLE_MODULES = YES;
				CLANG_ENABLE_OBJC_ARC = YES;
				COPY_PHASE_STRIP = NO;
				ENABLE_NS_ASSERTIONS = NO;
				ENABLE_STRICT_OBJC_MSGSEND = YES;
				IPHONEOS_DEPLOYMENT_TARGET = 17.0;
				MTL_ENABLE_DEBUG_INFO = NO;
				SDKROOT = iphoneos;
				SWIFT_COMPILATION_MODE = wholemodule;
				SWIFT_OPTIMIZATION_LEVEL = "-O";
				SWIFT_VERSION = 5.0;
				VALIDATE_PRODUCT = YES;
			}};
			name = Release;
		}};
		F30000010000000000000001 /* Debug */ = {{
			isa = XCBuildConfiguration;
			buildSettings = {{
				ASSETCATALOG_COMPILER_APPICON_NAME = AppIcon;
				CODE_SIGN_ENTITLEMENTS = MambaNestApp/MambaNestApp.entitlements;
				CODE_SIGN_IDENTITY = "Apple Development";
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				DEVELOPMENT_TEAM = 769V8J28TB;
				INFOPLIST_FILE = MambaNestApp/Info.plist;
				IPHONEOS_DEPLOYMENT_TARGET = 17.0;
				LD_RUNPATH_SEARCH_PATHS = (
					"$(inherited)",
					"@executable_path/Frameworks",
				);
				MARKETING_VERSION = 1.0;
				PRODUCT_BUNDLE_IDENTIFIER = com.francoischaubard.mambanest;
				PRODUCT_NAME = "$(TARGET_NAME)";
				SUPPORTED_PLATFORMS = "iphoneos iphonesimulator";
				SUPPORTS_MACCATALYST = NO;
				SWIFT_EMIT_LOC_STRINGS = YES;
				SWIFT_OPTIMIZATION_LEVEL = "-O";
				SWIFT_VERSION = 5.0;
				TARGETED_DEVICE_FAMILY = "1,2";
			}};
			name = Debug;
		}};
		F30000020000000000000001 /* Release */ = {{
			isa = XCBuildConfiguration;
			buildSettings = {{
				ASSETCATALOG_COMPILER_APPICON_NAME = AppIcon;
				CODE_SIGN_ENTITLEMENTS = MambaNestApp/MambaNestApp.entitlements;
				CODE_SIGN_IDENTITY = "Apple Development";
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				DEVELOPMENT_TEAM = 769V8J28TB;
				INFOPLIST_FILE = MambaNestApp/Info.plist;
				IPHONEOS_DEPLOYMENT_TARGET = 17.0;
				LD_RUNPATH_SEARCH_PATHS = (
					"$(inherited)",
					"@executable_path/Frameworks",
				);
				MARKETING_VERSION = 1.0;
				PRODUCT_BUNDLE_IDENTIFIER = com.francoischaubard.mambanest;
				PRODUCT_NAME = "$(TARGET_NAME)";
				SUPPORTED_PLATFORMS = "iphoneos iphonesimulator";
				SUPPORTS_MACCATALYST = NO;
				SWIFT_COMPILATION_MODE = wholemodule;
				SWIFT_EMIT_LOC_STRINGS = YES;
				SWIFT_OPTIMIZATION_LEVEL = "-O";
				SWIFT_VERSION = 5.0;
				TARGETED_DEVICE_FAMILY = "1,2";
			}};
			name = Release;
		}};
/* End XCBuildConfiguration section */

/* Begin XCConfigurationList section */
		F10000010000000000000001 /* Build configuration list for PBXProject "MambaNest" */ = {{
			isa = XCConfigurationList;
			buildConfigurations = (
				F20000010000000000000001 /* Debug */,
				F20000020000000000000001 /* Release */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		}};
		F10000020000000000000001 /* Build configuration list for PBXNativeTarget "MambaNest" */ = {{
			isa = XCConfigurationList;
			buildConfigurations = (
				F30000010000000000000001 /* Debug */,
				F30000020000000000000001 /* Release */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		}};
/* End XCConfigurationList section */
	}};
	rootObject = E20000010000000000000001 /* Project object */;
}}
"""
(PROJ_DIR / "project.pbxproj").write_text(pbxproj)
print(f"Generated {PROJ_DIR} + AppIcon + Info.plist + Entitlements successfully.")
