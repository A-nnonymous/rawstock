local LrView = import 'LrView'
local LrTasks = import 'LrTasks'
local LrPathUtils = import 'LrPathUtils'
local LrFileUtils = import 'LrFileUtils'
local LrDialogs = import 'LrDialogs'

local function shellQuote(s)
	local str = tostring(s)
	if WIN_ENV then
		-- Escape embedded quotes and protect trailing backslashes before closing quote.
		str = str:gsub('(\\*)"', '%1%1\\"')
		str = str:gsub('(\\+)$', '%1%1')
		return '"' .. str .. '"'
	end
	return "'" .. str:gsub("'", "'\\''") .. "'"
end

local function resolveBinary(customPath)
	if customPath and #customPath > 0 and LrFileUtils.exists(customPath) then
		return customPath
	end
	if WIN_ENV then
		local home = LrPathUtils.getStandardFilePath('home') or os.getenv('USERPROFILE') or ''
		local candidates = {}
		if _PLUGIN and _PLUGIN.path then
			table.insert(candidates, LrPathUtils.child(_PLUGIN.path, 'bin\\rawstock-desktop.exe'))
		end
		if #home > 0 then
			table.insert(candidates, LrPathUtils.child(home, '.cargo\\bin\\rawstock-desktop.exe'))
		end
		local userProfile = os.getenv('USERPROFILE')
		if userProfile and #userProfile > 0 then
			table.insert(candidates, userProfile .. '\\.cargo\\bin\\rawstock-desktop.exe')
		end
		for _, p in ipairs(candidates) do
			if LrFileUtils.exists(p) then
				return p
			end
		end
		return 'rawstock-desktop.exe'
	end
	local candidates = {
		'/usr/local/bin/rawstock-desktop',
		'/opt/homebrew/bin/rawstock-desktop',
		LrPathUtils.child(LrPathUtils.getStandardFilePath('home'), '.cargo/bin/rawstock-desktop'),
	}
	for _, p in ipairs(candidates) do
		if LrFileUtils.exists(p) then
			return p
		end
	end
	return 'rawstock-desktop'
end

local function readSmallFile(path)
	local f = io.open(path, 'r')
	if not f then
		return nil
	end
	local content = f:read('*a')
	f:close()
	return content
end

return {
	allowFileFormats = { 'TIFF' },
	allowColorSpaces = { 'ProPhotoRGB', 'DisplayP3', 'sRGB' },

	exportPresetFields = {
		{ key = 'rawstockBinary', default = '' },
		{ key = 'rawstockMode', default = 'develop' },
		{ key = 'rawstockStock', default = 'editorial_scan_800' },
		{ key = 'rawstockCustomCube', default = '' },
		{ key = 'rawstockFormat', default = '645' },
		{ key = 'rawstockHalation', default = 0.32 },
		{ key = 'rawstockGrain', default = 0.22 },
		{ key = 'rawstockExposureEv', default = 0.0 },
		{ key = 'rawstockOutputSpace', default = 'p3' },
	},

	updateExportSettings = function(exportSettings)
		-- Ensure 16-bit TIFF output so rawstock-desktop never receives 8-bit TIFFs.
		exportSettings.LR_format = 'TIFF'
		exportSettings.LR_export_bitDepth = 16
	end,

	sectionsForTopOfDialog = function(f, propertyTable)
		return {
			{
				title = 'Rawstock 81-Band Spectral Film & Optical FX',
				synopsis = LrView.bind { key = 'rawstockStock', object = propertyTable },
				f:row {
					f:static_text { title = 'Mode:', width = 110, alignment = 'right' },
					f:popup_menu {
						value = LrView.bind 'rawstockMode',
						items = {
							{ title = 'Full Scene-Linear Develop (Halation + Spectral Film + Grain)', value = 'develop' },
							{ title = 'Grain Only on Already-Graded TIFF (FxOnly - zero halation)', value = 'fx-only' },
						},
					},
				},
				f:row {
					f:static_text { title = 'Spectral Stock:', width = 110, alignment = 'right' },
					f:popup_menu {
						value = LrView.bind 'rawstockStock',
						items = {
							{ title = 'Editorial Scan 800 (LED Scanner + FX)', value = 'editorial_scan_800' },
							{ title = 'Urban Split 400 (Emerald-Amber + FX)', value = 'urban_split_neg' },
							{ title = 'Documentary Matte (Low-Sat Neutral)', value = 'documentary_matte' },
							{ title = 'Crisp Positive (Clean Reversal Slide)', value = 'crisp_positive' },
							{ title = 'Deep Silver Mono (High-Contrast B&W)', value = 'deep_silver_mono' },
							{ title = 'Portrait 160 (ISO 160 Tabular)', value = 'portrait_160' },
							{ title = 'Portrait 400 (ISO 400 Warm)', value = 'portrait_400' },
							{ title = 'Portrait 800 (ISO 800 Editorial)', value = 'portrait_800' },
							{ title = 'Studio Color 800 (RA-4 Print)', value = 'studio_color_800' },
							{ title = 'Daylight Print', value = 'daylight_print' },
							{ title = 'Warm Portrait', value = 'warm_portrait' },
							{ title = 'Cine Print', value = 'cine_print' },
							{ title = 'Vivid Positive (Reversal Slide)', value = 'vivid_positive' },
							{ title = 'Silver Pan 400 (Monochrome)', value = 'silver_pan_400' },
						},
					},
				},
				f:row {
					f:static_text { title = 'Custom .cube:', width = 110, alignment = 'right' },
					f:edit_field { value = LrView.bind 'rawstockCustomCube', width_in_chars = 30 },
					f:push_button {
						title = 'Browse...',
						action = function()
							local picked = LrDialogs.runOpenPanel {
								title = 'Select .cube 3D LUT',
								canChooseFiles = true,
								canChooseDirectories = false,
								allowsMultipleSelection = false,
								fileTypes = { 'cube' },
							}
							if picked and picked[1] then
								propertyTable.rawstockCustomCube = picked[1]
							end
						end,
					},
				},
				f:row {
					f:static_text { title = 'Film Format:', width = 110, alignment = 'right' },
					f:popup_menu {
						value = LrView.bind 'rawstockFormat',
						items = {
							{ title = '645 / GFX Medium Format (44x33 mm)', value = '645' },
							{ title = '35mm Full Frame (36x24 mm)', value = '35mm' },
							{ title = '4x5 Large Format (Ultra-Fine)', value = '4x5' },
						},
					},
				},
				f:row {
					f:static_text { title = 'Halation (0..1):', width = 110, alignment = 'right' },
					f:slider { value = LrView.bind 'rawstockHalation', min = 0.0, max = 1.0, width = 220 },
					f:edit_field { value = LrView.bind 'rawstockHalation', width_in_digits = 5, precision = 2 },
				},
				f:row {
					f:static_text { title = 'Grain (0..1):', width = 110, alignment = 'right' },
					f:slider { value = LrView.bind 'rawstockGrain', min = 0.0, max = 1.0, width = 220 },
					f:edit_field { value = LrView.bind 'rawstockGrain', width_in_digits = 5, precision = 2 },
				},
				f:row {
					f:static_text { title = 'Scene EV Shift:', width = 110, alignment = 'right' },
					f:slider { value = LrView.bind 'rawstockExposureEv', min = -3.0, max = 3.0, width = 220 },
					f:edit_field { value = LrView.bind 'rawstockExposureEv', width_in_digits = 5, precision = 2 },
				},
				f:row {
					f:static_text { title = 'Output Space:', width = 110, alignment = 'right' },
					f:popup_menu {
						value = LrView.bind 'rawstockOutputSpace',
						items = {
							{ title = 'Display P3 (16-bit TIFF)', value = 'p3' },
							{ title = 'sRGB (16-bit TIFF)', value = 'srgb' },
							{ title = 'ProPhoto RGB (16-bit TIFF)', value = 'prophoto' },
						},
					},
				},
				f:row {
					f:static_text { title = 'Binary Path:', width = 110, alignment = 'right' },
					f:edit_field { value = LrView.bind 'rawstockBinary', width_in_chars = 36 },
				},
				f:row {
					f:static_text { title = 'Workflow Tip:', width = 110, alignment = 'right' },
					f:static_text {
						title = 'FxOnly: use on photos already graded with Rawstock .xmp profiles. Develop: pair with Rawstock Linear 0EV (EV=0) or HighLat +4.5EV (EV=+2.0) DCP. Optional Custom .cube overrides Spectral Stock.',
						width_in_chars = 58,
						height_in_lines = 2,
					},
				},
			},
		}
	end,

	processRenderedPhotos = function(functionContext, exportContext)
		local exportSession = exportContext.exportSession
		local params = exportContext.propertyTable
		local bin = resolveBinary(params.rawstockBinary)
		local customCube = params.rawstockCustomCube

		exportContext:configureProgress { title = 'Rawstock Film FX' }

		for _, rendition in exportSession:renditions() do
			if exportContext:isCanceled() then
				break
			end
			local ok, pathOrMsg = rendition:waitForRender()
			if ok then
				local lookArg
				if customCube and #customCube > 0 then
					lookArg = '--cube ' .. shellQuote(customCube)
				else
					lookArg = '--stock ' .. shellQuote(params.rawstockStock)
				end

				local logPath = LrPathUtils.child(
					LrPathUtils.getStandardFilePath('temp'),
					'rawstock_lrc_last_err.log'
				)
				local innerCmd = string.format(
					'%s edit-in-place %s --mode %s %s --format %s --halation %.3f --grain %.3f --ev %.3f --output-space %s 2>%s',
					shellQuote(bin),
					shellQuote(pathOrMsg),
					shellQuote(params.rawstockMode),
					lookArg,
					shellQuote(params.rawstockFormat),
					tonumber(params.rawstockHalation) or 0.32,
					tonumber(params.rawstockGrain) or 0.22,
					tonumber(params.rawstockExposureEv) or 0.0,
					shellQuote(params.rawstockOutputSpace),
					shellQuote(logPath)
				)
				local cmd = WIN_ENV and ('cmd.exe /c "' .. innerCmd .. '"') or innerCmd
				local exitCode = LrTasks.execute(cmd)
				if exitCode ~= 0 then
					local errText = readSmallFile(logPath)
					if errText and #errText > 0 then
						rendition:uploadFailed('rawstock-desktop failed (' .. tostring(exitCode) .. '): ' .. errText)
					else
						rendition:uploadFailed('rawstock-desktop exited with status ' .. tostring(exitCode))
					end
				end
				if LrFileUtils.exists(logPath) then
					LrFileUtils.delete(logPath)
				end
			end
		end
	end,
}
