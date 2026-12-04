%%% File    : cl_SUITE
%%% Author  : Dan Gudmundsson
%%% Description : test cl

-module(cl_SUITE).
-export([all/0, init_per_suite/1, end_per_suite/1]).

-ifdef(OTP_RELEASE). %% this implies 21 or higher
-define(EXCEPTION(Class, Reason, Stacktrace), Class:Reason:Stacktrace).
-define(GET_STACK(Stacktrace), Stacktrace).
-else.
-define(EXCEPTION(Class, Reason, _), Class:Reason).
-define(GET_STACK(_), erlang:get_stacktrace()).
-endif.

-include("cl.hrl").

all() ->
    [{cl_test, all},
     {cl_basic, ct_test},
     {cl_binary_test, ct_test},
     {cl_buffer, all},
     {cl_image, all}
    ].

init_per_suite(Config) ->
    try
	io:format("Running init per SUITE: ~p~n", [Config]),
	CLU = clu:setup(),
	{ok, [Type|_]} = cl:get_device_info(clu:device(CLU), type),
	clu:teardown(CLU),
	[{type, Type}|Config]
    catch ?EXCEPTION(_, Reason, Stacktrace) ->
	    io:format("Skipping test case failed to figure out cl device~n"),
	    io:format("~p: ~p~n",[Reason, ?GET_STACK(Stacktrace)]),
	    {skip, "Can not find cl type"}
    end.

end_per_suite(_) ->
    ok.


