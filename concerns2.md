SECTION NUMBERING NOTE: Section 5 (Architect's Design Suggestions & Recommendations) is
assembled deterministically by the report builder, NOT by you. Do NOT emit a Section 5
heading or a 'Architect's Design Suggestions and Recommendation' section. Emit only the
'Complete Streets Vision & Equity Highlights' block above (no number) and Section 6.
Do NOT write sections 7+. End after section 6.
────────────────────────────────────────────────────────────────────────
---------------------------------------------------------------------------
ReadTimeout                               Traceback (most recent call last)
File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_transports/default.py:101, in map_httpcore_exceptions()
    100 try:
--> 101     yield
    102 except Exception as exc:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_transports/default.py:250, in HTTPTransport.handle_request(self, request)
    249 with map_httpcore_exceptions():
--> 250     resp = self._pool.handle_request(req)
    252 assert isinstance(resp.stream, typing.Iterable)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/connection_pool.py:256, in ConnectionPool.handle_request(self, request)
    255     self._close_connections(closing)
--> 256     raise exc from None
    258 # Return the response. Note that in this case we still have to manage
    259 # the point at which the response is closed.

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/connection_pool.py:236, in ConnectionPool.handle_request(self, request)
    234 try:
    235     # Send the request on the assigned connection.
--> 236     response = connection.handle_request(
    237         pool_request.request
    238     )
    239 except ConnectionNotAvailable:
    240     # In some cases a connection may initially be available to
    241     # handle a request, but then become unavailable.
    242     #
    243     # In this case we clear the connection and try again.

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/connection.py:103, in HTTPConnection.handle_request(self, request)
    101     raise exc
--> 103 return self._connection.handle_request(request)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/http11.py:136, in HTTP11Connection.handle_request(self, request)
    135         self._response_closed()
--> 136 raise exc

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/http11.py:106, in HTTP11Connection.handle_request(self, request)
     97 with Trace(
     98     "receive_response_headers", logger, request, kwargs
     99 ) as trace:
    100     (
    101         http_version,
    102         status,
    103         reason_phrase,
    104         headers,
    105         trailing_data,
--> 106     ) = self._receive_response_headers(**kwargs)
    107     trace.return_value = (
    108         http_version,
    109         status,
    110         reason_phrase,
    111         headers,
    112     )

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/http11.py:177, in HTTP11Connection._receive_response_headers(self, request)
    176 while True:
--> 177     event = self._receive_event(timeout=timeout)
    178     if isinstance(event, h11.Response):

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_sync/http11.py:217, in HTTP11Connection._receive_event(self, timeout)
    216 if event is h11.NEED_DATA:
--> 217     data = self._network_stream.read(
    218         self.READ_NUM_BYTES, timeout=timeout
    219     )
    221     # If we feed this case through h11 we'll raise an exception like:
    222     #
    223     #     httpcore.RemoteProtocolError: can't handle event type
   (...)    227     # perspective. Instead we handle this case distinctly and treat
    228     # it as a ConnectError.

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_backends/sync.py:126, in SyncStream.read(self, max_bytes, timeout)
    125 exc_map: ExceptionMapping = {socket.timeout: ReadTimeout, OSError: ReadError}
--> 126 with map_exceptions(exc_map):
    127     self._sock.settimeout(timeout)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/contextlib.py:158, in _GeneratorContextManager.__exit__(self, typ, value, traceback)
    157 try:
--> 158     self.gen.throw(typ, value, traceback)
    159 except StopIteration as exc:
    160     # Suppress StopIteration *unless* it's the same exception that
    161     # was passed to throw().  This prevents a StopIteration
    162     # raised inside the "with" statement from being suppressed.

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpcore/_exceptions.py:14, in map_exceptions(map)
     13     if isinstance(exc, from_exc):
---> 14         raise to_exc(exc) from exc
     15 raise

ReadTimeout: timed out

The above exception was the direct cause of the following exception:

ReadTimeout                               Traceback (most recent call last)
File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_base_client.py:1037, in SyncAPIClient.request(self, cast_to, options, stream, stream_cls)
   1036 try:
-> 1037     response = self._send_request(
   1038         request,
   1039         stream=stream or self._should_stream_response_body(request=request),
   1040         **kwargs,
   1041     )
   1042 except httpx.TimeoutException as err:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_client.py:440, in OpenAI._send_request(self, request, stream, **kwargs)
    432 @override
    433 def _send_request(
    434     self,
   (...)    438     **kwargs: Unpack[HttpxSendArgs],
    439 ) -> httpx.Response:
--> 440     return self._send_with_auth_retry(request, stream=stream, **kwargs)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_client.py:418, in OpenAI._send_with_auth_retry(self, request, stream, retried, **kwargs)
    416         used_workload_identity_auth = True
--> 418 response = super()._send_request(request, stream=stream, **kwargs)
    419 if (
    420     response.status_code == 401
    421     and self._workload_identity_auth is not None
    422     and used_workload_identity_auth
    423     and not retried
    424 ):

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_base_client.py:964, in SyncAPIClient._send_request(self, request, stream, **kwargs)
    957 def _send_request(
    958     self,
    959     request: httpx.Request,
   (...)    962     **kwargs: Unpack[HttpxSendArgs],
    963 ) -> httpx.Response:
--> 964     return self._client.send(request, stream=stream, **kwargs)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_client.py:914, in Client.send(self, request, stream, auth, follow_redirects)
    912 auth = self._build_request_auth(request, auth)
--> 914 response = self._send_handling_auth(
    915     request,
    916     auth=auth,
    917     follow_redirects=follow_redirects,
    918     history=[],
    919 )
    920 try:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_client.py:942, in Client._send_handling_auth(self, request, auth, follow_redirects, history)
    941 while True:
--> 942     response = self._send_handling_redirects(
    943         request,
    944         follow_redirects=follow_redirects,
    945         history=history,
    946     )
    947     try:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_client.py:979, in Client._send_handling_redirects(self, request, follow_redirects, history)
    977     hook(request)
--> 979 response = self._send_single_request(request)
    980 try:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_client.py:1014, in Client._send_single_request(self, request)
   1013 with request_context(request=request):
-> 1014     response = transport.handle_request(request)
   1016 assert isinstance(response.stream, SyncByteStream)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_transports/default.py:249, in HTTPTransport.handle_request(self, request)
    237 req = httpcore.Request(
    238     method=request.method,
    239     url=httpcore.URL(
   (...)    247     extensions=request.extensions,
    248 )
--> 249 with map_httpcore_exceptions():
    250     resp = self._pool.handle_request(req)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/contextlib.py:158, in _GeneratorContextManager.__exit__(self, typ, value, traceback)
    157 try:
--> 158     self.gen.throw(typ, value, traceback)
    159 except StopIteration as exc:
    160     # Suppress StopIteration *unless* it's the same exception that
    161     # was passed to throw().  This prevents a StopIteration
    162     # raised inside the "with" statement from being suppressed.

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/httpx/_transports/default.py:118, in map_httpcore_exceptions()
    117 message = str(exc)
--> 118 raise mapped_exc(message) from exc

ReadTimeout: timed out

The above exception was the direct cause of the following exception:

APITimeoutError                           Traceback (most recent call last)
Cell In[10], line 56
     52 
     53 LAT = None   # e.g. 26.1224  (set BOTH LAT and LON to enable the OSM lookup)
     54 LON = None   # e.g. -80.1373
     55 
---> 56 report, ranked = run_full_pipeline(
     57     query=(
     58         "Analyze this road image like a visionary complete-streets road architect. This is East 6th Street (locally signed as Pecan St), located in the Sixth Street Historic District in downtown Austin, Texas. Note that the corridor closes to vehicle traffic on weekend nights, when it functions as a de facto pedestrian plaza for the entertainment district's bar and restaurant crowds, but reverts to standard four-lane vehicle operation during the day. Evaluate safety, accessibility, traffic operations, urban design, and multimodal conflicts given this day/night operating contrast, and propose innovative evidence-based redesign solutions consistent with the historic ~80 ft right-of-way (no widening, no demolition, no changes to the streetwall) and human-centered street design principles."
     59     ),

File /blue/xiangyan/rithika/CRAG/code/dual_pipeline/runner.py:278, in run_full_pipeline(query, image_inputs, image_path, thread_id, hitl_enabled, hitl_callback, use_judge, rag_enabled, tavily_enabled, use_sample_vision, corpus_sources, community_context, use_gpt_interventions, lat, lon, road_name_hint)
    276 print("\n[PHASE 1] Running vision → retrieval → ideation...")
    277 try:
--> 278     completed, pause = stream_until_done_or_pause(
    279         pipeline_graph, config, initial_state, phase_label="PHASE 1"
    280     )
    281 except HitlPipelinePause as pause:
    282     print(f"\n[HITL PAUSE] {pause}")

File /blue/xiangyan/rithika/CRAG/code/dual_pipeline/hitl_helpers.py:178, in stream_until_done_or_pause(pipeline_graph, config, initial_state, phase_label)
    176 if phase_label:
    177     print(f"\n[{phase_label}] hop {_hop + 1}...")
--> 178 _, pause_exc = _stream_graph_or_pause(pipeline_graph, stream_input, config)
    179 if pause_exc is not None:
    180     return False, pause_exc

File /blue/xiangyan/rithika/CRAG/code/dual_pipeline/hitl_helpers.py:128, in _stream_graph_or_pause(pipeline_graph, stream_input, config)
    126 def _stream_graph_or_pause(pipeline_graph, stream_input, config: dict) -> Tuple[list, Optional[HitlPipelinePause]]:
    127     try:
--> 128         return stream_graph(pipeline_graph, stream_input, config), None
    129     except HitlPipelinePause as pause:
    130         return [], pause

File /blue/xiangyan/rithika/CRAG/code/dual_pipeline/hitl_helpers.py:119, in stream_graph(pipeline_graph, stream_input, config)
    117 def stream_graph(pipeline_graph, stream_input, config: dict) -> list:
    118     names = []
--> 119     for event in pipeline_graph.stream(stream_input, config):
    120         node_name = list(event.keys())[0] if event else "?"
    121         print(f"  ✓ {node_name}")

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langgraph/pregel/main.py:2759, in Pregel.stream(self, input, config, context, stream_mode, print_mode, output_keys, interrupt_before, interrupt_after, durability, subgraphs, debug, version, **kwargs)
   2757 for task in loop.match_cached_writes():
   2758     loop.output_writes(task.id, task.writes, cached=True)
-> 2759 for _ in runner.tick(
   2760     [t for t in loop.tasks.values() if not t.writes],
   2761     timeout=self.step_timeout,
   2762     get_waiter=get_waiter,
   2763     schedule_task=loop.accept_push,
   2764 ):
   2765     # emit output
   2766     yield from _output(
   2767         stream_mode,
   2768         print_mode,
   (...)   2774         _state_mapper,
   2775     )
   2776 loop.after_tick()

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langgraph/pregel/_runner.py:167, in PregelRunner.tick(self, tasks, reraise, timeout, retry_policy, get_waiter, schedule_task)
    165 t = tasks[0]
    166 try:
--> 167     run_with_retry(
    168         t,
    169         retry_policy,
    170         configurable={
    171             CONFIG_KEY_CALL: partial(
    172                 _call,
    173                 weakref.ref(t),
    174                 retry_policy=retry_policy,
    175                 futures=weakref.ref(futures),
    176                 schedule_task=schedule_task,
    177                 submit=self.submit,
    178             ),
    179         },
    180     )
    181     self.commit(t, None)
    182 except Exception as exc:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langgraph/pregel/_retry.py:126, in run_with_retry(task, retry_policy, configurable)
    124     task.writes.clear()
    125     # run the task
--> 126     return task.proc.invoke(task.input, config)
    127 except ParentCommand as exc:
    128     ns: str = config[CONF][CONFIG_KEY_CHECKPOINT_NS]

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langgraph/_internal/_runnable.py:656, in RunnableSeq.invoke(self, input, config, **kwargs)
    654     # run in context
    655     with set_config_context(config, run) as context:
--> 656         input = context.run(step.invoke, input, config, **kwargs)
    657 else:
    658     input = step.invoke(input, config)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langgraph/_internal/_runnable.py:400, in RunnableCallable.invoke(self, input, config, **kwargs)
    398         run_manager.on_chain_end(ret)
    399 else:
--> 400     ret = self.func(*args, **kwargs)
    401 if self.recurse and isinstance(ret, Runnable):
    402     return ret.invoke(input, config)

File /blue/xiangyan/rithika/CRAG/code/dual_pipeline/persona_nodes.py:516, in node_synthesize_report(state)
    512 _tracks_md = format_recommendation_tracks_markdown(_tracks_result)
    513 print(f"  [RecommendTracks] {len(_tracks_result.get('tracks') or [])} track(s) selected "
    514       f"(fallback={_tracks_result.get('differentiation_fallback')}).")
--> 516 report_text, ranked = synthesize_report(
    517     state["query"],
    518     state["interventions"],
    519     state["persona_scores"],
    520     state["all_chunks"],
    521     state["crag_verdicts"],
    522     state["evidence_gaps"],
    523     state["architect_obs"],
    524     state["architect_consensus"],
    525     vision_desc=state["vision_desc"],
    526     image_path=state.get("image_path"),
    527     persona_evaluations=state.get("persona_evaluations") or {},
    528     vision_error=state.get("vision_error", ""),
    529     osm_context=state.get("osm_context", ""),
    530     design_alternatives=_design_alternatives,
    531     recommended_alternative_index=_rec_idx,
    532     specialist_outputs=state.get("specialist_outputs") or [],
    533     cross_section=state.get("cross_section"),
    534     design_space=state.get("design_space") or {},
    535 )
    537 report_text = _strip_internal_markers(report_text)
    538 if _tracks_md and _tracks_md not in report_text:

File /blue/xiangyan/rithika/CRAG/code/dual_report/builder.py:283, in synthesize_report(query, interventions, persona_scores, context_chunks, crag_verdicts, evidence_gaps, architect_observations, architect_consensus, vision_desc, image_path, persona_evaluations, vision_error, osm_context, design_alternatives, recommended_alternative_index, specialist_outputs, cross_section, design_space)
    280 from dual_core import llm, _llm_text, log_token_usage
    281 _tokens_used = log_token_usage("synthesize_report", llm_prompt, max_context=120000)
--> 283 raw_body = _llm_text(llm.invoke(llm_prompt)).strip()
    285 _SOURCE_TAG = re.compile(r'\[SOURCE:\s*([^,\]]+),\s*([^\]]+)\]')
    286 footnotes = []

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langchain_core/language_models/chat_models.py:472, in BaseChatModel.invoke(self, input, config, stop, **kwargs)
    458 @override
    459 def invoke(
    460     self,
   (...)    465     **kwargs: Any,
    466 ) -> AIMessage:
    467     config = ensure_config(config)
    468     return cast(
    469         "AIMessage",
    470         cast(
    471             "ChatGeneration",
--> 472             self.generate_prompt(
    473                 [self._convert_input(input)],
    474                 stop=stop,
    475                 callbacks=config.get("callbacks"),
    476                 tags=config.get("tags"),
    477                 metadata=config.get("metadata"),
    478                 run_name=config.get("run_name"),
    479                 run_id=config.pop("run_id", None),
    480                 **kwargs,
    481             ).generations[0][0],
    482         ).message,
    483     )

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langchain_core/language_models/chat_models.py:1752, in BaseChatModel.generate_prompt(self, prompts, stop, callbacks, **kwargs)
   1743 @override
   1744 def generate_prompt(
   1745     self,
   (...)   1749     **kwargs: Any,
   1750 ) -> LLMResult:
   1751     prompt_messages = [p.to_messages() for p in prompts]
-> 1752     return self.generate(prompt_messages, stop=stop, callbacks=callbacks, **kwargs)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langchain_core/language_models/chat_models.py:1559, in BaseChatModel.generate(self, messages, stop, callbacks, tags, metadata, run_name, run_id, **kwargs)
   1556 for i, m in enumerate(input_messages):
   1557     try:
   1558         results.append(
-> 1559             self._generate_with_cache(
   1560                 m,
   1561                 stop=stop,
   1562                 run_manager=run_managers[i] if run_managers else None,
   1563                 **kwargs,
   1564             )
   1565         )
   1566     except BaseException as e:
   1567         if run_managers:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langchain_core/language_models/chat_models.py:1899, in BaseChatModel._generate_with_cache(self, messages, stop, run_manager, **kwargs)
   1897     result = generate_from_stream(iter(chunks))
   1898 elif inspect.signature(self._generate).parameters.get("run_manager"):
-> 1899     result = self._generate(
   1900         messages, stop=stop, run_manager=run_manager, **kwargs
   1901     )
   1902 else:
   1903     result = self._generate(messages, stop=stop, **kwargs)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langchain_openai/chat_models/base.py:1655, in BaseChatOpenAI._generate(self, messages, stop, run_manager, **kwargs)
   1653     _handle_openai_bad_request(e)
   1654 except openai.APIError as e:
-> 1655     _handle_openai_api_error(e)
   1656 except Exception as e:
   1657     if raw_response is not None and hasattr(raw_response, "http_response"):

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/langchain_openai/chat_models/base.py:1650, in BaseChatOpenAI._generate(self, messages, stop, run_manager, **kwargs)
   1643         return _construct_lc_result_from_responses_api(
   1644             response,
   1645             schema=original_schema_obj,
   1646             metadata=generation_info,
   1647             output_version=self.output_version,
   1648         )
   1649     else:
-> 1650         raw_response = self.client.with_raw_response.create(**payload)
   1651         response = raw_response.parse()
   1652 except openai.BadRequestError as e:

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_legacy_response.py:367, in to_raw_response_wrapper.<locals>.wrapped(*args, **kwargs)
    363 extra_headers[RAW_RESPONSE_HEADER] = "true"
    365 kwargs["extra_headers"] = extra_headers
--> 367 return cast(LegacyAPIResponse[R], func(*args, **kwargs))

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_utils/_utils.py:298, in required_args.<locals>.inner.<locals>.wrapper(*args, **kwargs)
    296             msg = f"Missing required argument: {quote(missing[0])}"
    297     raise TypeError(msg)
--> 298 return func(*args, **kwargs)

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/resources/chat/completions/completions.py:1215, in Completions.create(self, messages, model, audio, frequency_penalty, function_call, functions, logit_bias, logprobs, max_completion_tokens, max_tokens, metadata, modalities, n, parallel_tool_calls, prediction, presence_penalty, prompt_cache_key, prompt_cache_retention, reasoning_effort, response_format, safety_identifier, seed, service_tier, stop, store, stream, stream_options, temperature, tool_choice, tools, top_logprobs, top_p, user, verbosity, web_search_options, extra_headers, extra_query, extra_body, timeout)
   1168 @required_args(["messages", "model"], ["messages", "model", "stream"])
   1169 def create(
   1170     self,
   (...)   1212     timeout: float | httpx.Timeout | None | NotGiven = not_given,
   1213 ) -> ChatCompletion | Stream[ChatCompletionChunk]:
   1214     validate_response_format(response_format)
-> 1215     return self._post(
   1216         "/chat/completions",
   1217         body=maybe_transform(
   1218             {
   1219                 "messages": messages,
   1220                 "model": model,
   1221                 "audio": audio,
   1222                 "frequency_penalty": frequency_penalty,
   1223                 "function_call": function_call,
   1224                 "functions": functions,
   1225                 "logit_bias": logit_bias,
   1226                 "logprobs": logprobs,
   1227                 "max_completion_tokens": max_completion_tokens,
   1228                 "max_tokens": max_tokens,
   1229                 "metadata": metadata,
   1230                 "modalities": modalities,
   1231                 "n": n,
   1232                 "parallel_tool_calls": parallel_tool_calls,
   1233                 "prediction": prediction,
   1234                 "presence_penalty": presence_penalty,
   1235                 "prompt_cache_key": prompt_cache_key,
   1236                 "prompt_cache_retention": prompt_cache_retention,
   1237                 "reasoning_effort": reasoning_effort,
   1238                 "response_format": response_format,
   1239                 "safety_identifier": safety_identifier,
   1240                 "seed": seed,
   1241                 "service_tier": service_tier,
   1242                 "stop": stop,
   1243                 "store": store,
   1244                 "stream": stream,
   1245                 "stream_options": stream_options,
   1246                 "temperature": temperature,
   1247                 "tool_choice": tool_choice,
   1248                 "tools": tools,
   1249                 "top_logprobs": top_logprobs,
   1250                 "top_p": top_p,
   1251                 "user": user,
   1252                 "verbosity": verbosity,
   1253                 "web_search_options": web_search_options,
   1254             },
   1255             completion_create_params.CompletionCreateParamsStreaming
   1256             if stream
   1257             else completion_create_params.CompletionCreateParamsNonStreaming,
   1258         ),
   1259         options=make_request_options(
   1260             extra_headers=extra_headers,
   1261             extra_query=extra_query,
   1262             extra_body=extra_body,
   1263             timeout=timeout,
   1264             security={"bearer_auth": True},
   1265         ),
   1266         cast_to=ChatCompletion,
   1267         stream=stream or False,
   1268         stream_cls=Stream[ChatCompletionChunk],
   1269     )

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_base_client.py:1332, in SyncAPIClient.post(self, path, cast_to, body, content, options, files, stream, stream_cls)
   1323     warnings.warn(
   1324         "Passing raw bytes as `body` is deprecated and will be removed in a future version. "
   1325         "Please pass raw bytes via the `content` parameter instead.",
   1326         DeprecationWarning,
   1327         stacklevel=2,
   1328     )
   1329 opts = FinalRequestOptions.construct(
   1330     method="post", url=path, json_data=body, content=content, files=to_httpx_files(files), **options
   1331 )
-> 1332 return cast(ResponseT, self.request(cast_to, opts, stream=stream, stream_cls=stream_cls))

File /blue/xiangyan/rithika/CRAG/envs/crag/lib/python3.11/site-packages/openai/_base_client.py:1055, in SyncAPIClient.request(self, cast_to, options, stream, stream_cls)
   1052         continue
   1054     log.debug("Raising timeout error")
-> 1055     raise APITimeoutError(request=request) from err
   1056 except OpenAIError as err:
   1057     # Propagate OpenAIErrors as-is, without retrying or wrapping in APIConnectionError
   1058     raise err

APITimeoutError: Request timed out.
During task with name 'synthesize_report' and id '007dda90-78a7-2265-e0e4-969f138d369f'